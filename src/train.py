"""Train, tune and compare all models on the same split.

The winner is chosen by cross-validation accuracy on the training split.
The test set is only used to report scores, never to choose a model.

Run:  python -m src.train
Outputs:
  reports/metrics.csv                      - one row per model
  reports/figures/model_comparison.png     - accuracy / macro-F1 bar chart
  reports/figures/confusion_matrix_best.png
  models/best_model.joblib                 - scaler + best model, ready for prediction

Every model is a Pipeline that starts with a StandardScaler, so GridSearchCV
re-fits the scaler inside each fold on that fold's training rows only.
"""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures without opening windows
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.preprocess import RANDOM_STATE, get_train_test

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports"
FIGURES = REPORTS / "figures"
MODEL_FILE = PROJECT_ROOT / "models" / "best_model.joblib"

# name -> (model steps, small hyperparameter grid)
# Grid keys use the step name: "model__C" means "the C of the step called model".
MODELS = {
    "Logistic Regression": ([("model", LogisticRegression(max_iter=2000))], {"model__C": [0.1, 1, 10]}),
    "Decision Tree": (
        [("model", DecisionTreeClassifier(random_state=RANDOM_STATE))],
        {"model__max_depth": [10, 20, None]},
    ),
    "kNN": ([("model", KNeighborsClassifier())], {"model__n_neighbors": [1, 3, 5]}),
    "PCA (95%) + kNN": (
        [("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)), ("model", KNeighborsClassifier())],
        {"model__n_neighbors": [1, 3, 5]},
    ),
    "Random Forest": (
        [("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))],
        {"model__n_estimators": [100, 300]},
    ),
    "SVM (RBF)": ([("model", SVC(kernel="rbf"))], {"model__C": [1, 10], "model__gamma": ["scale"]}),
    "MLP": (
        [("model", MLPClassifier(max_iter=1000, random_state=RANDOM_STATE))],
        {"model__hidden_layer_sizes": [(64,), (128, 64)]},
    ),
}


def make_pipeline(steps):
    """Scaler first, then the model steps. Fitted again inside every CV fold."""
    pipeline = Pipeline([("scaler", StandardScaler())] + steps)
    # Keep column names between steps (the scaler hands the model a DataFrame).
    pipeline.set_output(transform="pandas")
    return pipeline


def main(models=MODELS):
    X_train, X_test, y_train, y_test = get_train_test()  # raw, unscaled
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    rows, best = [], None
    for name, (steps, grid) in models.items():
        start = time.time()
        search = GridSearchCV(make_pipeline(steps), grid, cv=cv, scoring="accuracy", n_jobs=-1)
        search.fit(X_train, y_train)            # tune on training data only
        y_pred = search.predict(X_test)         # report only, never used to choose
        row = {
            "model": name,
            "best_params": search.best_params_,
            "cv_accuracy": search.best_score_,
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_macro_f1": f1_score(y_test, y_pred, average="macro"),
            "train_seconds": time.time() - start,
        }
        rows.append(row)
        print(f"{name:20s} test acc = {row['test_accuracy']:.4f}  ({row['train_seconds']:.0f}s)")
        # Choose by CV accuracy (training data only). Choosing by test accuracy
        # would make the test score of the winner an optimistic estimate.
        if best is None or row["cv_accuracy"] > best[4]:
            best = (name, row["test_accuracy"], y_pred, search.best_estimator_, row["cv_accuracy"])

    results = pd.DataFrame(rows).sort_values("cv_accuracy", ascending=False)
    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS / "metrics.csv", index=False)

    # Comparison chart
    ax = results.set_index("model")[["cv_accuracy", "test_accuracy"]].plot.barh(figsize=(9, 5))
    ax.set(title="Model comparison (chosen by CV accuracy; test shown for reference)",
           xlabel="Accuracy", xlim=(0.5, 1.0))
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(FIGURES / "model_comparison.png", dpi=150)
    plt.close()

    # Confusion matrix of the best model
    name, acc, y_pred, best_estimator, _ = best
    fig, ax = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, colorbar=False,
                                            include_values=False, cmap="Blues")
    ax.set_title(f"Confusion matrix - {name} (test accuracy {acc:.3f})")
    plt.tight_layout()
    plt.savefig(FIGURES / "confusion_matrix_best.png", dpi=150)
    plt.close()

    save_best_model(best_estimator, name, acc, list(X_train.columns))

    summary = results[["model", "cv_accuracy", "test_accuracy", "test_macro_f1"]].round(4)
    print("\n", summary.to_string(index=False))
    return results


def save_best_model(pipeline, name, accuracy, features):
    """Save the best fitted pipeline (scaler + model), plus some info about it.

    Pipeline = raw features in -> scaled -> model -> letter out.
    GridSearchCV already re-fitted it on the whole training split, so it is ready to predict.
    """
    bundle = {
        "pipeline": pipeline,
        "model_name": name,
        "test_accuracy": accuracy,
        "features": features,  # column order the pipeline expects
    }
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_FILE)
    print(f"Saved best model ({name}) to {MODEL_FILE.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
