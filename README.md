# Grad Engine and ML Learning

This is a playground for learning my ways through Machine Learning topics

## Layout

Standard Python "src layout": project code in `src/`, tests mirrored in `tests/`.

```
pyproject.toml        project + pytest config, dependencies (managed with uv)
src/
  micrograd/          one package per Zero to Hero project
tests/
  checks.py           shared section()/check() helpers (the ✓ output)
  conftest.py         seeds random before every test
  micrograd/          tests for src/micrograd
```

## Setup and tests

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                         # create .venv, install the project + pytest
uv run pytest                                   # every test
uv run pytest tests/micrograd                   # one project
uv run pytest tests/micrograd/test_engine.py    # one file
```

## micrograd

A tiny scalar autograd engine and neural network, built step by step by hand.

| File | What it holds |
|---|---|
| [src/micrograd/engine.py](src/micrograd/engine.py) | `Value`: operations, expression graph, `backward()` |
| [src/micrograd/nn.py](src/micrograd/nn.py) | `Neuron`, `Layer`, `MLP` (with `parameters()` and `zero_grad()`) |
| [src/micrograd/train.py](src/micrograd/train.py) | `mse_loss()` and the gradient-descent `train()` loop |

Tests: one section per learning step, each check asserted against an expected value.

| Test file | Covers |
|---|---|
| [tests/micrograd/test_engine.py](tests/micrograd/test_engine.py) | Steps 1–9: `Value`, graph, backprop, `tanh`, `-`, `**`, `/` |
| [tests/micrograd/test_nn.py](tests/micrograd/test_nn.py) | Step 10: `Neuron`, `Layer`, `MLP` |
| [tests/micrograd/test_train.py](tests/micrograd/test_train.py) | Step 11: loss, `zero_grad`, training loop |
