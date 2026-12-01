"""Step-by-step checks for the micrograd engine.

Run from inside micrograd/:
    python3 test_engine.py

Each step prints its goal, then one line per check:
    ✓ <expression>    = <actual>    (expected <expected>)
Any wrong value raises an AssertionError and stops the run.
"""
import math

from engine import Value

H = 0.0001  # nudge size for numerical gradient checks
checks_passed = 0


# ---------------------------------------------------------------- helpers


def section(step, title, goal):
    print()
    print("=" * 72)
    print(f"Step {step}: {title}")
    print(f"Goal: {goal}")
    print("-" * 72)


def fmt(value):
    return f"{value:.6g}" if isinstance(value, float) else repr(value)


def check(expr, actual, expected, tol=1e-9):
    """Print one aligned result line and assert it matches."""
    global checks_passed
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        ok = math.isclose(actual, expected, abs_tol=tol)
    else:
        ok = actual == expected
    mark = "✓" if ok else "✗"
    print(f"  {mark} {expr:<34} = {fmt(actual):<26} (expected {fmt(expected)})")
    assert ok, f"{expr}: got {actual!r}, expected {expected!r}"
    checks_passed += 1


def prev_data(v):
    """Sorted .data of a node's parents, so set order doesn't matter."""
    return sorted(p.data for p in v._prev)


# ---------------------------------------------------------------- steps


def test_step1_value():
    section(1, "Value wraps a number", "store data and print nicely")
    a = Value(2.0)
    check("Value(2.0).data", a.data, 2.0)
    check("repr(Value(2.0))", repr(a), "Value(data=2.0)")


def test_step2_add_mul():
    section(2, "Add and multiply", "+ and * return NEW Values; inputs stay unchanged")
    a, b, c = Value(2.0), Value(5.0), Value(10.0)
    check("a + b", (a + b).data, 7.0)
    check("a * b", (a * b).data, 10.0)
    check("a * b + c", (a * b + c).data, 20.0)
    check("a after the ops (unchanged)", a.data, 2.0)


def test_step3_graph():
    section(3, "Expression graph", "each result remembers its op and parents")
    a, b, c = Value(2.0), Value(5.0), Value(10.0)
    d = a * b + c
    check("d._op", d._op, "+")
    check("parents of d", prev_data(d), [10.0, 10.0])
    e = next(p for p in d._prev if p._op == "*")
    check("e._op  (the a*b node)", e._op, "*")
    check("parents of e", prev_data(e), [2.0, 5.0])
    check("c._op  (leaf)", c._op, "")
    check("parents of c  (leaf)", prev_data(c), [])


def test_step4_numerical_gradients():
    section(4, "Gradients by hand", "nudge each input by h and measure how d moves")
    a, b, c = Value(2.0), Value(5.0), Value(10.0)
    d = (a * b + c).data
    check("dd/da ≈ b", ((Value(2.0 + H) * b + c).data - d) / H, 5.0, tol=1e-3)
    check("dd/db ≈ a", ((a * Value(5.0 + H) + c).data - d) / H, 2.0, tol=1e-3)
    check("dd/dc ≈ 1", ((a * b + Value(10.0 + H)).data - d) / H, 1.0, tol=1e-3)


def test_step5_manual_backward():
    section(5, "_backward closures", "chain rule per op, called by hand in reverse order")
    a, b, c = Value(2.0), Value(5.0), Value(10.0)
    e = a * b
    d = e + c
    d.grad = 1.0
    d._backward()
    e._backward()
    check("a.grad", a.grad, 5.0)
    check("b.grad", b.grad, 2.0)
    check("c.grad", c.grad, 1.0)
    check("e.grad", e.grad, 1.0)

    print("  -- wrong order: e._backward() before d._backward() --")
    a, b, c = Value(2.0), Value(5.0), Value(10.0)
    e = a * b
    d = e + c
    d.grad = 1.0
    e._backward()  # e.grad is still 0 here
    d._backward()
    check("a.grad  (lost, order matters)", a.grad, 0.0)
    check("b.grad  (lost, order matters)", b.grad, 0.0)


def test_step6_backward():
    section(6, "backward()", "topological sort fills every grad in one call")
    a, b, c = Value(2.0), Value(5.0), Value(10.0)
    d = a * b + c
    d.backward()
    check("a.grad", a.grad, 5.0)
    check("b.grad", b.grad, 2.0)
    check("c.grad", c.grad, 1.0)

    x = Value(3.0)
    (x * x).backward()
    check("x.grad for x*x  (2x, reuse)", x.grad, 6.0)


def test_step7_plain_numbers():
    section(7, "Plain numbers", "ints/floats work on either side of + and *")
    a = Value(2.0)
    check("1 + a", (1 + a).data, 3.0)
    check("a + 1", (a + 1).data, 3.0)
    check("2 * a", (2 * a).data, 4.0)
    check("a * 2", (a * 2).data, 4.0)

    f = 3 * a + 1
    f.backward()
    check("a.grad for 3a + 1", a.grad, 3.0)


def test_step8_tanh():
    section(8, "tanh", "activation function; local gradient is 1 - t²")
    x = Value(0.8814)
    y = x.tanh()
    y.backward()
    check("tanh(0.8814)  (≈ 1/√2)", y.data, 0.7071, tol=1e-4)
    check("x.grad  (1 - t²)", x.grad, 0.5, tol=1e-4)
    numerical = (Value(0.8814 + H).tanh().data - Value(0.8814).tanh().data) / H
    check("numerical check of x.grad", numerical, 0.5, tol=1e-3)

    print("  -- one neuron: o = tanh(x1*w1 + x2*w2 + b) --")
    x1, x2 = Value(2.0), Value(0.0)
    w1, w2 = Value(-3.0), Value(1.0)
    b = Value(6.8814)
    o = (x1 * w1 + x2 * w2 + b).tanh()
    o.backward()
    check("o", o.data, 0.7071, tol=1e-4)
    check("w1.grad", w1.grad, 1.0, tol=1e-4)
    check("w2.grad  (its input x2 is 0)", w2.grad, 0.0)


def test_step9_neg_sub_pow():
    section(9, "Negation, subtraction, powers", "everything the loss (pred - target)**2 needs")
    check("-Value(3.0)", (-Value(3.0)).data, -3.0)

    a = Value(5.0)
    check("a - 2", (a - 2).data, 3.0)
    check("10 - a", (10 - a).data, 5.0)

    a = Value(3.0)
    f = a**2
    f.backward()
    check("a**2", f.data, 9.0)
    check("a.grad for a**2  (2a)", a.grad, 6.0)

    a = Value(10.0)
    f = a / 2
    f.backward()
    check("a / 2", f.data, 5.0)
    check("a.grad for a / 2", a.grad, 0.5)

    pred, target = Value(3.0), Value(5.0)
    loss = (pred - target) ** 2
    loss.backward()
    check("loss = (pred - target)**2", loss.data, 4.0)
    check("pred.grad  (2·(pred - target))", pred.grad, -4.0)


if __name__ == "__main__":
    test_step1_value()
    test_step2_add_mul()
    test_step3_graph()
    test_step4_numerical_gradients()
    test_step5_manual_backward()
    test_step6_backward()
    test_step7_plain_numbers()
    test_step8_tanh()
    test_step9_neg_sub_pow()
    print()
    print("=" * 72)
    print(f"All {checks_passed} checks passed.")
