"""Step-by-step checks for nn.py (Neuron, Layer, ...).

Run from inside micrograd/:
    python3 test_nn.py

Weights are random, so most checks test shapes and ranges, not exact
values. Where exact values matter, the test sets the weights by hand.
"""
import random

import test_engine
from test_engine import section, check
from engine import Value
from nn import Neuron, Layer


def all_values(items):
    return all(isinstance(p, Value) for p in items)


def raises(error, fn, *args):
    """True if calling fn(*args) raises the given error type."""
    try:
        fn(*args)
    except error:
        return True
    return False


def test_step10a_neuron():
    section("10a", "Neuron", "weighted sum of inputs + bias, squashed by tanh")
    n = Neuron(3)
    params = n.parameters()
    check("len(Neuron(3).parameters())", len(params), 4)
    check("parameters are all Values", all_values(params), True)
    check("weights start in (-1, 1)", all(-1 < w.data < 1 for w in n.w), True)

    out = n([1.0, 2.0, 3.0])
    check("n(x) returns a Value", isinstance(out, Value), True)
    check("-1 < n(x) < 1  (tanh range)", -1 < out.data < 1, True)

    print("  -- fixed weights: same neuron as Step 8 --")
    n = Neuron(2)
    n.w = [Value(-3.0), Value(1.0)]
    n.b = Value(6.8814)
    out = n([2.0, 0.0])
    out.backward()
    check("tanh(2·-3 + 0·1 + 6.8814)", out.data, 0.7071, tol=1e-4)
    check("w1.grad  (x1 · (1 - t²))", n.w[0].grad, 1.0, tol=1e-4)
    check("w2.grad  (its input is 0)", n.w[1].grad, 0.0)
    check("b.grad   (1 - t²)", n.b.grad, 0.5, tol=1e-4)


def test_step10b_layer():
    section("10b", "Layer", "nout neurons side by side, all fed the same input")
    layer = Layer(3, 4)
    check("len(layer.neurons)", len(layer.neurons), 4)

    outs = layer([1.0, 2.0, 3.0])
    check("len(Layer(3, 4)(x))  (one per neuron)", len(outs), 4)
    check("outputs are all Values", all_values(outs), True)
    check("all outputs in (-1, 1)", all(-1 < o.data < 1 for o in outs), True)
    check("neurons differ (own random weights)", len({o.data for o in outs}), 4)

    params = layer.parameters()
    check("len(layer.parameters())  (4 × 4)", len(params), 16)
    check("parameters list is flat Values", all_values(params), True)
    check("no parameter listed twice", len({id(p) for p in params}), 16)

    print("  -- single-neuron layer unwraps its output --")
    single = Layer(3, 1)
    out = single([1.0, 2.0, 3.0])
    check("Layer(3, 1)(x) is a Value, not a list", isinstance(out, Value), True)

    # Found while experimenting: zip() stops at the shorter list, so a
    # wrong-sized input used to run silently and drop values. Neuron.__call__
    # should assert that len(x) matches its number of weights.
    print("  -- wrong input size must fail loudly, not be silently truncated --")
    check("Neuron(2) given 3 inputs raises", raises(AssertionError, Neuron(2), [1.0, 2.0, 3.0]), True)
    check("Neuron(3) given 2 inputs raises", raises(AssertionError, Neuron(3), [1.0, 2.0]), True)
    check("Layer(2, 1) given 3 inputs raises", raises(AssertionError, Layer(2, 1), [1.0, 2.0, 3.0]), True)
    check("Layer(2, 4) given 3 inputs raises", raises(AssertionError, Layer(2, 4), [1.0, 2.0, 3.0]), True)
    check("right size still works", isinstance(Layer(2, 1)([1.0, 2.0]), Value), True)


def test_step10c_mlp():
    section("10c", "MLP", "layers chained: each layer's outputs feed the next")
    try:
        from nn import MLP
    except ImportError:
        check("MLP class exists in nn.py", False, True)

    mlp = MLP(3, [4, 4, 1])
    check("len(mlp.layers)  for [4, 4, 1]", len(mlp.layers), 3)
    check("neurons per layer", [len(l.neurons) for l in mlp.layers], [4, 4, 1])
    check("inputs per neuron, per layer", [len(l.neurons[0].w) for l in mlp.layers], [3, 4, 4])

    params = mlp.parameters()
    check("len(mlp.parameters())  (16+20+5)", len(params), 41)
    check("parameters list is flat Values", all_values(params), True)
    check("no parameter listed twice", len({id(p) for p in params}), 41)

    out = mlp([2.0, 3.0, -1.0])
    check("MLP(3, [4, 4, 1])(x) is one Value", isinstance(out, Value), True)
    check("-1 < output < 1  (tanh range)", -1 < out.data < 1, True)

    outs = MLP(3, [4, 2])([2.0, 3.0, -1.0])
    check("MLP(3, [4, 2])(x) gives 2 outputs", len(outs), 2)

    print("  -- backprop reaches every weight and bias --")
    out.backward()
    check("every parameter has grad != 0", all(p.grad != 0 for p in params), True)

    print("  -- fixed weights: x → 2 hidden neurons → 1 output --")
    mlp = MLP(1, [2, 1])
    h1, h2 = mlp.layers[0].neurons
    h1.w, h1.b = [Value(1.0)], Value(0.0)    # h1 = tanh( 0.5)
    h2.w, h2.b = [Value(-1.0)], Value(0.0)   # h2 = tanh(-0.5)
    o = mlp.layers[1].neurons[0]
    o.w, o.b = [Value(1.0), Value(-1.0)], Value(0.0)  # out = tanh(h1 - h2)
    check("tanh(tanh(0.5) - tanh(-0.5))", mlp([0.5]).data, 0.727894, tol=1e-6)

    print("  -- wrong input size still fails loudly --")
    check("MLP(3, [4, 1]) given 2 inputs raises", raises(AssertionError, MLP(3, [4, 1]), [1.0, 2.0]), True)


if __name__ == "__main__":
    random.seed(42)  # same random weights every run
    test_step10a_neuron()
    test_step10b_layer()
    test_step10c_mlp()
    print()
    print("=" * 72)
    print(f"All {test_engine.checks_passed} checks passed.")
