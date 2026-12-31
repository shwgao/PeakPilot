# Third-party notices

PeakPilot's original code is licensed under the [MIT License](LICENSE). The copyright
line retains the project's earlier contributor name, PEAKTRAGE Contributors.

The following examples incorporate third-party source. Each file contains its copyright
and the complete MIT permission and warranty notice so that a generated copy retains them.
Keep those notices when redistributing a model file or a program derived from it.

## ClimaX

[examples/climax.py](examples/climax.py) adapts code from Microsoft ClimaX.
Copyright (c) Microsoft Corporation. [MIT license](https://github.com/microsoft/ClimaX/blob/6d5d354ffb4b91bb684f430b98e8f6f8af7c7f7c/LICENSE).

- [Model and variable embedding](https://github.com/microsoft/ClimaX/blob/6d5d354ffb4b91bb684f430b98e8f6f8af7c7f7c/src/climax/arch.py)
- [Parallel patch embedding](https://github.com/microsoft/ClimaX/blob/6d5d354ffb4b91bb684f430b98e8f6f8af7c7f7c/src/climax/parallelpatchembed.py)
- [Latitude-weighted error](https://github.com/microsoft/ClimaX/blob/6d5d354ffb4b91bb684f430b98e8f6f8af7c7f7c/src/climax/utils/metrics.py)

The example combines the modules, uses synthetic weather fields, defines a fixed grid,
and supplies a scalar training loss and a kernel hint. The sinusoidal grid is computed
locally using PyTorch. The upstream position-embedding utility is omitted.

## Enformer

[examples/enformer.py](examples/enformer.py) adapts code from enformer-pytorch.
Copyright (c) 2021 Phil Wang. [MIT license](https://github.com/lucidrains/enformer-pytorch/blob/29cd2529f31cc41456da7511e720d730f0bdd19d/LICENSE).

- [Network, pooling, relative attention and loss](https://github.com/lucidrains/enformer-pytorch/blob/29cd2529f31cc41456da7511e720d730f0bdd19d/enformer_pytorch/modeling_enformer.py)
- [Sequence encoding](https://github.com/lucidrains/enformer-pytorch/blob/29cd2529f31cc41456da7511e720d730f0bdd19d/enformer_pytorch/data.py)

The example uses a standalone PyTorch model, synthetic inputs, a 200-position crop
and the human prediction head. No datasets, pretrained weights or TensorFlow tables
are distributed.

The links pin the source revisions used to review these adaptations. The exact revisions
originally imported were not recorded. Dependencies listed in pyproject.toml and
requirements.txt are installed separately and remain subject to their own licenses.
