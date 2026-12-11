"""Shared test data: a small fake dataset with the real column names.

Tests never download the real UCI file, so they run offline and in seconds.
"""

import numpy as np
import pandas as pd
import pytest

from src.data import COLUMNS

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def make_fake_letters(n_rows=1040, seed=0):
    """Each letter gets its own typical feature values plus random noise (0-15 like the real data)."""
    rng = np.random.default_rng(seed)
    centres = {letter: np.random.default_rng(i).integers(0, 16, 16) for i, letter in enumerate(LETTERS)}
    y = np.array(LETTERS * (n_rows // len(LETTERS)))
    X = np.array([centres[letter] for letter in y]) + rng.integers(-3, 4, (len(y), 16))
    df = pd.DataFrame(np.clip(X, 0, 15), columns=COLUMNS[1:])
    df.insert(0, "letter", y)
    return df


@pytest.fixture
def fake_data(monkeypatch):
    """Make get_train_test() use the fake dataset instead of the real file."""
    df = make_fake_letters()
    monkeypatch.setattr("src.preprocess.load_data", lambda: df.copy())
    return df
