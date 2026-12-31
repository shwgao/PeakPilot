"""Run scaled-down examples through forward and backward without a GPU."""
import numpy as np
import pytest
import torch

from examples import tiny


def test_tiny():
    model = tiny.get_model()
    inputs, _, _ = tiny.get_inputs(1)
    tiny.get_loss(model(inputs)).backward()
    assert all(p.grad is not None for p in model.parameters())


def test_climax_uses_latitude_weighted_loss_once():
    pytest.importorskip("timm")
    from examples import climax
    model = climax.Model(climax.model_config.default_vars, embed_dim=24, num_heads=4,
                         depth=1, decoder_depth=1, drop_path=0, drop_rate=0)
    inputs, batch_indices, _ = climax.get_inputs(1)
    assert batch_indices == [0, 1, 3]
    loss = climax.get_loss(model(inputs))
    loss.backward()
    with torch.no_grad():
        prediction = model.eval()(inputs)
        lat = np.linspace(-90, 90, 32, endpoint=False) + 90 / 32
        weights = torch.tensor(np.cos(np.deg2rad(lat)), dtype=torch.float32)
        expected = ((prediction - inputs[-1]).square() * weights[:, None]).mean() / weights.mean()
        torch.testing.assert_close(loss, expected)
    assert model.head[-1].weight.grad is not None


def test_enformer_uses_targets_and_head():
    pytest.importorskip("einops")
    from examples import enformer
    model = enformer.Model(dim=96, depth=1, heads=4, output_heads={"human": 9},
                           target_length=8, num_downsamples=3, dim_divisible_by=8)
    inputs = torch.randint(0, 5, (2, 128)), torch.rand(2, 8, 9)
    loss = enformer.get_loss(model(inputs))
    loss.backward()
    grad = model._heads["human"][0].weight.grad
    assert torch.isfinite(loss) and torch.isfinite(grad).all() and grad.abs().sum() > 0
    with torch.no_grad():
        assert model.eval()(inputs).shape == inputs[1].shape
