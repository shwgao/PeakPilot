"""Replace one module's kernel by an equivalent one, when the model is built.

  split_projection   MultiheadAttention with separate query, key and value projections
  fused_elementwise  a stateless GELU compiled into one operation

These are applied only where the model file lists them in KERNELS, with what was measured there.
"""

import types

import torch
from torch import nn
from torch.nn import functional as F


def split_projection(self, query, key, value, key_padding_mask=None, need_weights=True,
                     attn_mask=None, average_attn_weights=True, is_causal=False):
    if query.ndim != 3 or not self.batch_first or not self._qkv_same_embed_dim:
        raise ValueError("split_projection needs batched, batch_first inputs of one embedding size")
    d = self.embed_dim
    result, weights = F.multi_head_attention_forward(
        query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1),
        d, self.num_heads, None, self.in_proj_bias, self.bias_k, self.bias_v,
        self.add_zero_attn, self.dropout, self.out_proj.weight, self.out_proj.bias,
        training=self.training, key_padding_mask=key_padding_mask, need_weights=need_weights,
        attn_mask=attn_mask, use_separate_proj_weight=True,
        q_proj_weight=self.in_proj_weight[:d], k_proj_weight=self.in_proj_weight[d:2*d],
        v_proj_weight=self.in_proj_weight[2*d:], average_attn_weights=average_attn_weights,
        is_causal=is_causal)
    return result.transpose(0, 1), weights


def apply(model, action):
    """action: {"boundary": "a.b", "variant": one of the names above}"""
    module = model.get_submodule(action["boundary"])
    variant = action["variant"]
    original = module.forward
    if variant == "split_projection":
        if not isinstance(module, nn.MultiheadAttention):
            raise ValueError("split_projection applies to nn.MultiheadAttention")
        module.forward = types.MethodType(split_projection, module)
    elif variant == "fused_elementwise":
        if type(module).__name__ != "GELU" or list(module.parameters()) or list(module.buffers()) \
                or list(module.children()):
            raise ValueError("fused_elementwise applies to a stateless GELU")
        module.forward = torch.compile(original, fullgraph=True)
    else:
        raise ValueError(f"unknown kernel variant: {variant}")
    return model
