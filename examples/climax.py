# SPDX-License-Identifier: MIT
# Adapted from https://github.com/microsoft/ClimaX. See THIRD_PARTY_NOTICES.md.
# MIT License
#
# Copyright (c) Microsoft Corporation.
# Copyright (c) 2025 PEAKTRAGE Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Block, PatchEmbed, trunc_normal_
from timm.layers import to_2tuple


def _get_conv2d_weights(
    in_channels,
    out_channels,
    kernel_size,
):
    weight = torch.empty(out_channels, in_channels, *kernel_size)
    return weight


def _get_conv2d_biases(out_channels):
    bias = torch.empty(out_channels)
    return bias


class ParallelVarPatchEmbed(nn.Module):
    """Variable to Patch Embedding with multiple variables in a single kernel. Key idea is to use Grouped Convolutions.

    Args:
        max_vars (int): Maximum number of variables
        img_size (int): Image size
        patch_size (int): Patch size
        embed_dim (int): Embedding dimension
        norm_layer (nn.Module, optional): Normalization layer. Defaults to None.
        flatten (bool, optional): Flatten the output. Defaults to True.
    """

    def __init__(self, max_vars: int, img_size, patch_size, embed_dim, norm_layer=None, flatten=True):
        super().__init__()
        self.max_vars = max_vars
        self.img_size = to_2tuple(img_size)
        self.patch_size = to_2tuple(patch_size)
        self.grid_size = (img_size[0] // self.patch_size[0], img_size[1] // self.patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.flatten = flatten

        grouped_weights = torch.stack(
            [_get_conv2d_weights(1, embed_dim, self.patch_size) for _ in range(max_vars)], dim=0
        )
        self.proj_weights = nn.Parameter(grouped_weights)
        grouped_biases = torch.stack([_get_conv2d_biases(embed_dim) for _ in range(max_vars)], dim=0)
        self.proj_biases = nn.Parameter(grouped_biases)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self):
        for idx in range(self.max_vars):
            nn.init.kaiming_uniform_(self.proj_weights[idx], a=math.sqrt(5))
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.proj_weights[idx])
            if fan_in != 0:
                bound = 1 / math.sqrt(fan_in)
                nn.init.uniform_(self.proj_biases[idx], -bound, bound)

    def forward(self, x, vars=None):
        B, C, H, W = x.shape
        if vars is None:
            vars = range(self.max_vars)
        weights = self.proj_weights[vars].flatten(0, 1)
        biases = self.proj_biases[vars].flatten(0, 1)

        groups = len(vars)
        proj = F.conv2d(x, weights, biases, groups=groups, stride=self.patch_size)
        if self.flatten:
            proj = proj.reshape(B, groups, -1, *proj.shape[-2:])
            proj = proj.flatten(3).transpose(2, 3)

        proj = self.norm(proj)
        return proj

def _fourier_features(position, width):
    """Use paired sine and cosine channels with periods spaced on a log scale."""
    if width % 2:
        raise ValueError("Expected an even number of channels per axis")
    frequency = torch.logspace(0, -4, width // 2 + 1, dtype=torch.float64)[:-1]
    phase = torch.outer(position.flatten().double(), frequency)
    return torch.cat((phase.sin(), phase.cos()), dim=1).float()


def lat_weighted_mse(pred, y, vars, lat, mask=None):
    """Latitude weighted mean squared error

    Allows to weight the loss by the cosine of the latitude to account for gridding differences at equator vs. poles.

    Args:
        y: [B, V, H, W]
        pred: [B, V, H, W]
        vars: list of variable names
        lat: H
    """

    error = (pred - y) ** 2  # [N, C, H, W]

    # lattitude weights
    w_lat = np.cos(np.deg2rad(lat))
    w_lat = w_lat / w_lat.mean()  # (H, )
    w_lat = torch.from_numpy(w_lat).unsqueeze(0).unsqueeze(-1).to(dtype=error.dtype, device=error.device)  # (1, H, 1)

    loss_dict = {}
    with torch.no_grad():
        for i, var in enumerate(vars):
            if mask is not None:
                loss_dict[var] = (error[:, i] * w_lat * mask).sum() / mask.sum()
            else:
                loss_dict[var] = (error[:, i] * w_lat).mean()

    if mask is not None:
        loss_dict["loss"] = ((error * w_lat.unsqueeze(1)).mean(dim=1) * mask).sum() / mask.sum()
    else:
        loss_dict["loss"] = (error * w_lat.unsqueeze(1)).mean(dim=1).mean()

    return loss_dict


class Model(nn.Module):
    """Implements the ClimaX model as described in the paper,
    https://arxiv.org/abs/2301.10343

    Args:
        default_vars (list): list of default variables to be used for training
        img_size (list): image size of the input data
        patch_size (int): patch size of the input data
        embed_dim (int): embedding dimension
        depth (int): number of transformer layers
        decoder_depth (int): number of decoder layers
        num_heads (int): number of attention heads
        mlp_ratio (float): ratio of mlp hidden dimension to embedding dimension
        drop_path (float): stochastic depth rate
        drop_rate (float): dropout rate
        parallel_patch_embed (bool): whether to use parallel patch embedding
    """

    def __init__(
        self,
        default_vars,
        img_size=[32, 64],
        patch_size=2,
        embed_dim=1024,
        depth=8,
        decoder_depth=2,
        num_heads=16,
        mlp_ratio=4.0,
        drop_path=0.1,
        drop_rate=0.1,
        parallel_patch_embed=False,
    ):
        super().__init__()

        self.img_size = img_size
        self.patch_size = patch_size
        self.default_vars = default_vars
        self.parallel_patch_embed = parallel_patch_embed
        # variable tokenization: separate embedding layer for each input variable
        if self.parallel_patch_embed:
            self.token_embeds = ParallelVarPatchEmbed(len(default_vars), img_size, patch_size, embed_dim)
            self.num_patches = self.token_embeds.num_patches
        else:
            self.token_embeds = nn.ModuleList(
                [PatchEmbed(img_size, patch_size, 1, embed_dim) for i in range(len(default_vars))]
            )
            self.num_patches = self.token_embeds[0].num_patches

        # variable embedding to denote which variable each token belongs to
        # helps in aggregating variables
        self.var_embed, self.var_map = self.create_var_embedding(embed_dim)

        # variable aggregation: a learnable query and a single-layer cross attention
        self.var_query = nn.Parameter(torch.zeros(1, 1, embed_dim), requires_grad=True)
        self.var_agg = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

        # positional embedding and lead time embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim), requires_grad=True)
        self.lead_time_embed = nn.Linear(1, embed_dim)

        # --------------------------------------------------------------------------

        # ViT backbone
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList(
            [
                # Block(
                #     embed_dim,
                #     num_heads,
                #     mlp_ratio,
                #     qkv_bias=True,
                #     drop_path=dpr[i],
                #     norm_layer=nn.LayerNorm,
                #     drop=drop_rate,
                # )
                Block(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    qkv_bias=True,
                    drop_path=dpr[i],
                    norm_layer=nn.LayerNorm,
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

        # --------------------------------------------------------------------------

        # prediction head
        self.head = nn.ModuleList()
        for _ in range(decoder_depth):
            self.head.append(nn.Linear(embed_dim, embed_dim))
            self.head.append(nn.GELU())
        self.head.append(nn.Linear(embed_dim, len(self.default_vars) * patch_size**2))
        self.head = nn.Sequential(*self.head)

        # --------------------------------------------------------------------------

        self.initialize_weights()

    def initialize_weights(self):
        rows, cols = (size // self.patch_size for size in self.img_size)
        y, x = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
        channels = self.pos_embed.size(-1) // 2
        with torch.no_grad():
            axes = [_fourier_features(axis, channels) for axis in (x, y)]
            self.pos_embed.copy_(torch.cat(axes, dim=1).unsqueeze(0))
            variables = torch.arange(len(self.default_vars))
            self.var_embed.copy_(_fourier_features(variables, 2 * channels).unsqueeze(0))

        # token embedding layer
        if self.parallel_patch_embed:
            for i in range(len(self.token_embeds.proj_weights)):
                w = self.token_embeds.proj_weights[i].data
                trunc_normal_(w.view([w.shape[0], -1]), std=0.02)
        else:
            for i in range(len(self.token_embeds)):
                w = self.token_embeds[i].proj.weight.data
                trunc_normal_(w.view([w.shape[0], -1]), std=0.02)

        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def create_var_embedding(self, dim):
        var_embed = nn.Parameter(torch.zeros(1, len(self.default_vars), dim), requires_grad=True)
        var_map = {}
        idx = 0
        for var in self.default_vars:
            var_map[var] = idx
            idx += 1
        return var_embed, var_map

    def get_var_ids(self, vars, device):
        ids = np.array([self.var_map[var] for var in vars])
        return torch.from_numpy(ids).to(device)

    def get_var_emb(self, var_emb, vars):
        ids = self.get_var_ids(vars, var_emb.device)
        return var_emb[:, ids, :]

    def unpatchify(self, x: torch.Tensor, h=None, w=None):
        """
        x: (B, L, V * patch_size**2)
        return imgs: (B, V, H, W)
        """
        p = self.patch_size
        c = len(self.default_vars)
        h = self.img_size[0] // p if h is None else h // p
        w = self.img_size[1] // p if w is None else w // p
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum("nhwpqc->nchpwq", x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, w * p))
        return imgs

    def aggregate_variables(self, x: torch.Tensor):
        """
        x: B, V, L, D
        """
        b, _, l, _ = x.shape
        x = torch.einsum("bvld->blvd", x)
        x = x.flatten(0, 1)  # BxL, V, D

        var_query = self.var_query.repeat_interleave(x.shape[0], dim=0)
        x, _ = self.var_agg(var_query, x, x)  # BxL, D
        x = x.squeeze()

        x = x.unflatten(dim=0, sizes=(b, l))  # B, L, D
        return x

    def forward_encoder(self, x: torch.Tensor, lead_times: torch.Tensor, variables):
        # x: `[B, V, H, W]` shape.

        if isinstance(variables, list):
            variables = tuple(variables)

        # tokenize each variable separately
        embeds = []
        if self.parallel_patch_embed:
            var_ids = self.get_var_ids(variables, x.device)
            x = self.token_embeds(x, var_ids)  # B, V, L, D
        else:
            for i, name in enumerate(variables):
                embeds.append(self.token_embeds[self.var_map[name]](x[:, i : i + 1]))
            x = torch.stack(embeds, dim=1)  # B, V, L, D

        # add variable embedding
        var_embed = self.get_var_emb(self.var_embed, variables)
        x = x + var_embed.unsqueeze(2)  # B, V, L, D

        # variable aggregation
        x = self.aggregate_variables(x)  # B, L, D

        # add pos embedding
        x = x + self.pos_embed

        # add lead time embedding
        lead_time_emb = self.lead_time_embed(lead_times.unsqueeze(-1))  # B, D
        lead_time_emb = lead_time_emb.unsqueeze(1)
        x = x + lead_time_emb  # B, L, D

        x = self.pos_drop(x)

        # apply Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        return x

    def forward(self, inputs):
        """Train on five fields with cosine latitude weights, or return predictions."""
        x, lead_times, variables, y = inputs
        features = self.forward_encoder(x, lead_times, variables)
        preds = self.unpatchify(self.head(features))
        fields = model_config.out_variables
        preds = preds[:, self.get_var_ids(tuple(fields), preds.device)]
        if not self.training:
            return preds
        height = preds.shape[-2]
        lat = (np.arange(height) + 0.5) * (180.0 / height) - 90.0
        return lat_weighted_mse(preds, y, fields, lat)["loss"]


class ModelConfigGlobal:
    def __init__(self,
                 default_vars=None,
                 img_size=None,
                 patch_size=2,
                 embed_dim=1024,
                 depth=8,
                 decoder_depth=2,
                 num_heads=16,
                 mlp_ratio=4,
                 drop_path=0.1,
                 drop_rate=0.1):
        if default_vars is None:
            default_vars = [
                "land_sea_mask", "orography", "lattitude", "2m_temperature",
                "10m_u_component_of_wind", "10m_v_component_of_wind", "geopotential_50",
                "geopotential_250", "geopotential_500", "geopotential_600", "geopotential_700",
                "geopotential_850", "geopotential_925", "u_component_of_wind_50",
                "u_component_of_wind_250", "u_component_of_wind_500", "u_component_of_wind_600",
                "u_component_of_wind_700", "u_component_of_wind_850", "u_component_of_wind_925",
                "v_component_of_wind_50", "v_component_of_wind_250", "v_component_of_wind_500",
                "v_component_of_wind_600", "v_component_of_wind_700", "v_component_of_wind_850",
                "v_component_of_wind_925", "temperature_50", "temperature_250", "temperature_500",
                "temperature_600", "temperature_700", "temperature_850", "temperature_925",
                "relative_humidity_50", "relative_humidity_250", "relative_humidity_500",
                "relative_humidity_600", "relative_humidity_700", "relative_humidity_850",
                "relative_humidity_925", "specific_humidity_50", "specific_humidity_250",
                "specific_humidity_500", "specific_humidity_600", "specific_humidity_700",
                "specific_humidity_850", "specific_humidity_925"
            ]
        if img_size is None:
            img_size = [32, 64]

        self.out_variables = ["geopotential_500", "temperature_850", "2m_temperature",
                              "10m_u_component_of_wind", "10m_v_component_of_wind"]
        self.predict_range = 72

        self.default_vars = default_vars
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.decoder_depth = decoder_depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.drop_path = drop_path
        self.drop_rate = drop_rate


model_config = ModelConfigGlobal()


# ---- what PeakPilot reads from this file ----

# Prior from an earlier H100 (batch 51) run. Search measures and checks the generated program.
KERNELS = [{"variant": "split_projection", "paths": ["var_agg"],
            "gain_mib": 1204.4, "extra_ms": -28.7, "correct": True}]


def get_model():
    model = Model(
        default_vars=model_config.default_vars,
        img_size=model_config.img_size,
        patch_size=model_config.patch_size,
        embed_dim=model_config.embed_dim,
        depth=model_config.depth,
        decoder_depth=model_config.decoder_depth,
        num_heads=model_config.num_heads,
        mlp_ratio=model_config.mlp_ratio,
        drop_path=model_config.drop_path,
        drop_rate=model_config.drop_rate,
    )
    return model


def get_inputs(batch_size):
    x = torch.randn(batch_size, 48, 32, 64, dtype=torch.float32)
    y = torch.randn(batch_size, 5, 32, 64, dtype=torch.float32)
    lead_times = torch.tensor([model_config.predict_range]*batch_size, dtype=torch.float32)
    variables = model_config.default_vars
    inputs = (x, lead_times, variables, y)
    batch_index = [0, 1, 3]
    is_batched = True
    return inputs, batch_index, is_batched


def get_loss(output):
    """The training forward already returns the weighted MSE."""
    return output
