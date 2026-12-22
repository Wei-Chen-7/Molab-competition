# Generative Modeling via Drifting — a 2D playground

An interactive [marimo](https://marimo.io) notebook for the molab competition. It explains
*Generative Modeling via Drifting* (Deng et al., [arXiv:2602.04770](https://arxiv.org/abs/2602.04770)):
watch a cloud of 2D points drift onto a target distribution, turn the knobs that make it work or
break it, then see the same loss train a one-step digit generator.

Everything is in one file: `drifting_playground.py`.

## Run it

With [uv](https://docs.astral.sh/uv/) (installs the dependencies listed at the top of the file):

```bash
uvx marimo edit --sandbox drifting_playground.py   # edit
uvx marimo run --sandbox drifting_playground.py    # read-only app
```

Or with pip:

```bash
pip install marimo numpy matplotlib scikit-learn torch torchvision
marimo edit drifting_playground.py
```

## Requirements

- Python ≥ 3.11
- marimo, numpy, matplotlib, scikit-learn, torch, torchvision
- No GPU needed. A first full run takes about a minute on a 4-core CPU.
- The first run downloads MNIST; without a network it falls back to scikit-learn's 8×8 digits.

MNIST and the trained digit weights are cached in `drifting_demo/` inside the system temp folder.
Delete the `.pt` file there to retrain.
