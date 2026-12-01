"""Step-by-step checks for training (Step 11).

Run from inside micrograd/:
    python3 test_train.py

Expected API (to be written):
    nn.py     MLP.zero_grad()                      set every parameter's grad to 0
    train.py  mse_loss(preds, targets) -> Value    sum of (pred - target)**2
    train.py  train(model, xs, ys, steps, lr)      gradient descent loop,
                                                   returns a list of float losses,
                                                   one per step (before that step's update)
"""
import random

import test_engine
from test_engine import section, check
from engine import Value
from nn import MLP

# Tiny dataset: 4 examples, 3 inputs each, target is +1 or -1.
XS = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
YS = [1.0, -1.0, -1.0, 1.0]


def import_train():
    try:
        from train import mse_loss, train
    except ImportError:
        check("train.py has mse_loss and train", False, True)
    return mse_loss, train


def test_step11a_loss():
    section("11a", "Loss", "one number that says how wrong the predictions are")
    mse_loss, _ = import_train()

    p1, p2 = Value(0.5), Value(-0.5)
    loss = mse_loss([p1, p2], [1.0, -1.0])
    check("mse_loss returns a Value", isinstance(loss, Value), True)
    check("(0.5-1)² + (-0.5+1)²", loss.data, 0.5)

    loss.backward()
    check("p1.grad  (2·(0.5 - 1)):  push up", p1.grad, -1.0)
    check("p2.grad  (2·(-0.5 + 1)): push down", p2.grad, 1.0)

    perfect = mse_loss([Value(1.0), Value(-1.0)], [1.0, -1.0])
    check("perfect predictions → loss 0", perfect.data, 0.0)


def test_step11b_zero_grad():
    section("11b", "zero_grad", "clear old grads, since backward() adds with +=")
    mlp = MLP(3, [4, 4, 1])
    check("MLP has a zero_grad() method", hasattr(mlp, "zero_grad"), True)

    mlp(XS[0]).backward()
    params = mlp.parameters()
    check("after backward: some grads != 0", any(p.grad != 0 for p in params), True)
    mlp.zero_grad()
    check("after zero_grad: all 41 grads == 0", all(p.grad == 0 for p in params), True)


def test_step11c_train():
    section("11c", "Training loop", "forward → loss → zero_grad → backward → update")
    _, train = import_train()

    print("  -- one small step must lower the loss --")
    mlp = MLP(3, [4, 4, 1])
    before = [p.data for p in mlp.parameters()]
    losses = train(mlp, XS, YS, steps=2, lr=0.01)
    after = [p.data for p in mlp.parameters()]
    check("train returns one loss per step", len(losses), 2)
    check("losses are plain floats", all(isinstance(l, float) for l in losses), True)
    check("parameters changed", before != after, True)
    check("loss[1] < loss[0]", losses[1] < losses[0], True)

    print("  -- full training: 100 steps, lr = 0.05 --")
    mlp = MLP(3, [4, 4, 1])
    losses = train(mlp, XS, YS, steps=100, lr=0.05)
    print(f"     loss: start {losses[0]:.4f} → end {losses[-1]:.4f}")
    check("final loss < 10% of starting loss", losses[-1] < losses[0] / 10, True)
    check("final loss < 0.05", losses[-1] < 0.05, True)

    preds = [mlp(x).data for x in XS]
    for x, y, p in zip(XS, YS, preds):
        check(f"pred for {x} ≈ {y:+.0f}", p, y, tol=0.2)

if __name__ == "__main__":
    random.seed(42)  # same random weights every run
    test_step11a_loss()
    test_step11b_zero_grad()
    test_step11c_train()
    print()
    print("=" * 72)
    print(f"All {test_engine.checks_passed} checks passed.")
