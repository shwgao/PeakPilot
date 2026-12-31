# Contributing to PeakPilot

Run the tests from a clean checkout using Python 3.10. For CPU development on Linux,
install the CPU builds before resolving the extras.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[examples,test]' build twine ruff
python -m pip check
ruff check --select F peaktriage examples scripts tests
python -m pytest -q -rs
```

For a rewrite, include a test comparing outputs and gradients with PyTorch on more than
one input. Cover repeated indices, boundary values and unsupported configurations where
relevant. For a search change, test the final decision using deterministic measurements.
Keep synthetic data small and local.

## CUDA integration

Use an idle GPU and the reference environment in [README.md](README.md). On a CUDA
development host with the [optional extension prerequisites](docs/USER_GUIDE.md#3-read-the-result),
run the full integration suite and both search modes.

```bash
PEAKTRIAGE_TEST_CONV=1 python -m pytest -q -rs
python -m peaktriage optimize examples/tiny.py --batch-size 8 --max-trials 2 --check-steps 3
python -m peaktriage optimize examples/tiny.py --batch-size 8 --budget-pct 75 --max-trials 1 --check-steps 3
```

Repeat an identical search to check reuse, then run with `--no-cache` to force measurements.
Check the reported program with `python -m peaktriage check` before training. A short
integration run only exercises the workflow. Use the default horizon and your own data
for validation before reporting performance.

## Release checks

Build from a clean checkout and inspect both distributions.

```bash
python -m build
python -m twine check --strict dist/*
python scripts/check_dist.py
```

Test the installed wheel outside the source tree as in the [CI workflow](.github/workflows/ci.yml).
Submit a small reproducible case with a bug report. Include the command, versions, device,
and observed versus expected behavior. Remove private paths, model code and data from
logs or reports before sharing them. Include source and license details for adapted code.
