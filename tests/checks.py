"""Shared helpers for readable, asserted test output.

Every test prints a header per learning step, then one line per check:
    ✓ <expression>    = <actual>    (expected <expected>)
A wrong value prints ✗ and raises AssertionError, which pytest reports.
"""
import math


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
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        ok = math.isclose(actual, expected, abs_tol=tol)
    else:
        ok = actual == expected
    mark = "✓" if ok else "✗"
    print(f"  {mark} {expr:<34} = {fmt(actual):<26} (expected {fmt(expected)})")
    assert ok, f"{expr}: got {actual!r}, expected {expected!r}"


def raises(error, fn, *args):
    """True if calling fn(*args) raises the given error type."""
    try:
        fn(*args)
    except error:
        return True
    return False
