# Grad Engine and ML Learning

This is a playground for learning my ways through Machine Learning topics

## micrograd

A tiny scalar autograd engine and neural network, built step by step by hand.

| File | What it holds |
|---|---|
| [micrograd/engine.py](micrograd/engine.py) | `Value`: operations, expression graph, `backward()` |
| [micrograd/nn.py](micrograd/nn.py) | `Neuron`, `Layer`, `MLP` (with `parameters()` and `zero_grad()`) |
| [micrograd/train.py](micrograd/train.py) | `mse_loss()` and the gradient-descent `train()` loop |

### Tests

One section per learning step, each check asserted against an expected value.

| Test file | Covers |
|---|---|
| [micrograd/test_engine.py](micrograd/test_engine.py) | Steps 1–9: `Value`, graph, backprop, `tanh`, `-`, `**`, `/` |
| [micrograd/test_nn.py](micrograd/test_nn.py) | Step 10: `Neuron`, `Layer`, `MLP` |
| [micrograd/test_train.py](micrograd/test_train.py) | Step 11: loss, `zero_grad`, training loop |

Run them:

```bash
cd micrograd
python3 test_engine.py
python3 test_nn.py
python3 test_train.py
```
