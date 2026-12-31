"""Train with a program PeakPilot returned. Run from the repository's root folder:

    python -m examples.train runs/climax/budget-pct-60/programs/PROGRAM.py --batch-size 51
"""
import argparse

import torch

from peaktriage.api import plain_state_dict
from peaktriage.contract import (build_model, load_model_module, resolve_loss,
                                 resolve_optimizer, seed_everything, to_device)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("program")
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save", help="write a checkpoint that the original model can load")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        ap.error("steps and batch size must be positive")
    seed_everything(args.seed)

    module = load_model_module(args.program)
    model = build_model(module).to(args.device).train()
    optimizer = resolve_optimizer(module, model)
    if optimizer is None:
        ap.error("the model has no optimizer or trainable parameters")
    loss_fn = resolve_loss(module)                                  # your loss
    for step in range(args.steps):
        batch = to_device(module.get_inputs(args.batch_size)[0], args.device)       # your data loader
        loss = loss_fn(model(batch))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        print(f"step {step}  loss {loss.item():.4f}")
    if args.device.startswith("cuda"):
        print(f"peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    if args.save:
        torch.save(plain_state_dict(model), args.save)


if __name__ == "__main__":
    main()
