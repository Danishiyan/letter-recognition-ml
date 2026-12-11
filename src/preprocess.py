"""Preprocessing: stratified train/test split.

Scaling is NOT done here. Each model in src/train.py is a Pipeline that starts
with its own StandardScaler, so the scaler is re-fitted inside every
cross-validation fold on that fold's training rows only. Scaling the whole
training split here would let each fold's validation rows influence the mean
and standard deviation that the model was tuned with (a small leak).
"""

from sklearn.model_selection import train_test_split

from src.data import load_data
from src.features import add_engineered_features

RANDOM_STATE = 42
TEST_SIZE = 0.2


def get_train_test(engineered: bool = True):
    """Return the RAW (unscaled) X_train, X_test, y_train, y_test."""
    df = load_data()
    if engineered:
        df = add_engineered_features(df)

    X = df.drop(columns="letter")
    y = df["letter"]

    # stratify=y keeps the same share of every letter in train and test
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_train_test()
    print("Train:", X_train.shape, "| Test:", X_test.shape)
    print("Raw feature range in train:", X_train.values.min(), "to", round(X_train.values.max(), 2))
