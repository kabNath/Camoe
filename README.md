# CAMoE — Channel-Aware Mixture-of-Experts

[![tests](https://github.com/kabNath/camoe/actions/workflows/ci.yml/badge.svg)](https://github.com/kabNath/camoe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/pypi/v/camoe.svg)](https://pypi.org/project/camoe/)
[![Release](https://img.shields.io/github/v/release/kabNath/camoe)](https://github.com/kabNath/camoe/releases/latest)

A CPU-runnable proof of concept for a mixture-of-experts router that uses wireless channel quality to choose between a local fallback and remote specialists.

**What it demonstrates:** PyTorch model design, routing and communication-cost objectives, matched controls, multi-seed evaluation, deterministic experiment design, model packaging and ONNX inference.

## Try it

```bash
pip install camoe
```

From a clone:

```bash
pip install -e ".[dev]"
python demo.py
pytest -v
```

The demo is a single-seed walkthrough, not the confirmatory experiment.

- [Browser routing lab](spaces-static/) · [Interactive notebook](notebooks/explore.ipynb)
- [Published checkpoints](https://huggingface.co/Nathan226/camoe-channel-aware-moe)
- [PyPI](https://pypi.org/project/camoe/) · [Releases](https://github.com/kabNath/Camoe/releases)

## Results and limitations

The pre-registered 60-seed synthetic experiment reports a **+3.699 percentage-point** accuracy difference, channel-aware minus decoy (95% bootstrap CI [+2.163, +5.210]). The interval excludes zero but does not establish a gain of at least 3 points. The secondary cost contrast is inconclusive (its interval includes zero).

This is a small synthetic MoE model, not a deployed LLM or a production wireless system.

- [Technical guide: experiments, model verification and reproduction](docs/TECHNICAL_GUIDE.md)
- [Confirmatory report](results/CONFIRMATORY_RESULT.md) · [Protocol](PREREGISTRATION.md) · [Model card](MODEL_CARD.md)
- [Raw confirmatory results](results/confirmatory.jsonl)

## Project map

| Path | Purpose |
|---|---|
| `camoe/` | Experts, routing, training and visualisation |
| `benchmarks/`, `results/` | Exploratory and confirmatory evaluation |
| `tests/` | Model, routing, export and checkpoint regression tests |
| `checkpoints/manifest.json` | Checkpoint provenance |
| `notebooks/`, `assets/` | Walkthrough and technical figures |
| `spaces-static/`, `spaces/`, `app.py` | Browser and Python demonstrations |
| [RELEASE.md](RELEASE.md) | Historical v0.1.0 release dossier |

[MIT license](LICENSE).
