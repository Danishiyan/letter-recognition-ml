import joblib
import pandas as pd

import src.train as train
from src.predict import predict_letters
from tests.conftest import make_fake_letters


def run_small_training(tmp_path, monkeypatch):
    """Train 2 quick models with all outputs written to a temporary folder."""
    monkeypatch.setattr(train, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(train, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(train, "FIGURES", tmp_path / "reports" / "figures")
    monkeypatch.setattr(train, "MODEL_FILE", tmp_path / "models" / "best_model.joblib")
    models = {name: train.MODELS[name] for name in ["Logistic Regression", "kNN"]}
    return train.main(models)


def test_winner_is_chosen_by_cv_accuracy(fake_data, tmp_path, monkeypatch):
    results = run_small_training(tmp_path, monkeypatch)
    bundle = joblib.load(train.MODEL_FILE)

    best_by_cv = results.loc[results["cv_accuracy"].idxmax(), "model"]
    assert bundle["model_name"] == best_by_cv


def test_saved_pipeline_scales_raw_rows_itself(fake_data, tmp_path, monkeypatch):
    run_small_training(tmp_path, monkeypatch)
    bundle = joblib.load(train.MODEL_FILE)

    # the first step is a scaler, so callers pass RAW features
    assert list(bundle["pipeline"].named_steps)[0] == "scaler"
    new_rows = make_fake_letters(n_rows=52, seed=1).drop(columns="letter")
    predictions = predict_letters(new_rows, bundle)
    assert len(predictions) == 52
    assert set(predictions) <= set(pd.Series(fake_data["letter"]).unique())
