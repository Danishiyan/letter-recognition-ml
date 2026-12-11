from src.preprocess import TEST_SIZE, get_train_test


def test_split_is_raw_and_stratified(fake_data):
    X_train, X_test, y_train, y_test = get_train_test(engineered=False)

    # raw values: still the original 0-15 integers, NOT scaled to mean 0
    assert X_train.values.min() >= 0 and X_train.values.max() <= 15
    assert len(X_test) == int(len(fake_data) * TEST_SIZE)
    # no row is in both train and test
    assert set(X_train.index).isdisjoint(X_test.index)
    # stratified: every letter appears in the test set
    assert y_test.nunique() == 26
