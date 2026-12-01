"""pytest setup shared by every test under tests/."""
import random

import pytest


@pytest.fixture(autouse=True)
def fixed_seed():
    """Same random weights every run, so results are repeatable."""
    random.seed(42)
