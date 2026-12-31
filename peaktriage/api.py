"""Use a program PeakPilot returned from your own training script.

    from peaktriage.api import load_model, plain_state_dict, load_plain_state_dict

    model = load_model("runs/my_model/lowest/programs/r5_trial7.py").cuda()

Checkpointed and chunked modules sit inside a wrapper, which adds one segment to the names of the
parameters below it. The two state-dict helpers remove and restore that segment, so checkpoints stay
interchangeable with the original model's.
"""
import torch

from peaktriage.contract import build_model, load_model_module

WRAPPER = "_checkpoint_wrapped_module."


def load_model(program: str) -> torch.nn.Module:
    """The model of a program file (yours or a generated one), with its rewrites applied."""
    return build_model(load_model_module(program))


def plain_state_dict(model: torch.nn.Module) -> dict:
    """`model.state_dict()` under the original model's names."""
    return {k.replace(WRAPPER, ""): v for k, v in model.state_dict().items()}


def load_plain_state_dict(model: torch.nn.Module, state: dict, strict: bool = True):
    """Load a state dict that uses the original model's names into a rewritten model."""
    renamed = {k: state[k.replace(WRAPPER, "")] for k in model.state_dict() if k.replace(WRAPPER, "") in state}
    known = {k.replace(WRAPPER, "") for k in model.state_dict()}
    renamed.update({k: v for k, v in state.items() if k not in known})      # reported by strict loading
    return model.load_state_dict(renamed, strict=strict)
