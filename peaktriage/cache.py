"""Bind reusable artifacts to the code, configuration and inputs that produced them."""
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=1)
def implementation():
    root = Path(__file__).resolve().parent
    files = sorted(p for p in root.rglob("*") if p.suffix in {".py", ".cpp"})
    return fingerprint([(str(p.relative_to(root)), digest(p)) for p in files])


def fingerprint(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def environment():
    import torch
    import numpy

    return {"implementation": implementation(), "python": sys.version.split()[0],
            "torch": str(torch.__version__), "cudnn": torch.backends.cudnn.version(),
            "numpy": numpy.__version__, "cuda": torch.version.cuda,
            "precision": os.environ.get("PT_AMP", ""),
            "validation_precision": os.environ.get("PT_AMP_VALIDATE") or os.environ.get("PT_AMP", "")}


def write_json(path, data):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=1, default=str) + "\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class StepCache:
    """Only publish a completion record after all outputs are valid JSON.

    A generated program can be overwritten while a search is in progress.
    Match by content, including the original and any gradient tolerance file.
    """
    def __init__(self, cmd, out, env):
        self.outputs = [out]
        self.stamp = out.with_suffix(out.suffix + ".cache")
        args = list(cmd[2:])
        for flag in ("--program", "--model", "--original", "--candidate", "--envelope-floors"):
            if flag in args:
                i = args.index(flag) + 1
                args[i] = digest(args[i])
        if "--profile" in args:
            i = args.index("--profile") + 1
            folder = Path(args[i])
            args[i] = {p.name: digest(p) for p in (folder / "train.json", folder / "nograd.json") if p.is_file()}
        for flag in ("--out", "--measure-out"):
            if flag in args:
                i = args.index(flag) + 1
                if flag == "--measure-out":
                    self.outputs.append(Path(args[i]))
                args[i] = None
        self.key = fingerprint([args, environment(), env.get("PT_AMP", ""),
                                env.get("PT_AMP_VALIDATE", ""), env.get("CUDA_VISIBLE_DEVICES")])

    def valid(self):
        try:
            record = json.loads(self.stamp.read_text())
            return (isinstance(record, dict) and record.get("key") == self.key
                    and record.get("outputs") == [digest(p) for p in self.outputs])
        except (OSError, ValueError):
            return False

    def reset(self):
        self.stamp.unlink(missing_ok=True)
        for path in self.outputs:
            path.unlink(missing_ok=True)

    def finish(self):
        try:
            for path in self.outputs:
                if not isinstance(json.loads(path.read_text()), dict):
                    return False
            write_json(self.stamp, {"key": self.key, "outputs": [digest(p) for p in self.outputs]})
            return True
        except (OSError, ValueError):
            return False
