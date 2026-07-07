"""Train step: TF-IDF + LogisticRegression, hyperparameters tuned by Optuna."""
from pathlib import Path
import joblib
import optuna
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

MODEL_PATH = Path("models/model.joblib")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def build_pipeline(C: float, ngram_max: int, min_df: int) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, ngram_max), min_df=min_df)),
        ("clf", LogisticRegression(C=C, max_iter=1000)),
    ])


def train(data_path: str = "data/raw.csv", n_trials: int = 10) -> Path:
    df = pd.read_csv(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    def objective(trial: optuna.Trial) -> float:
        pipe = build_pipeline(
            C=trial.suggest_float("C", 0.01, 10, log=True),
            ngram_max=trial.suggest_int("ngram_max", 1, 2),
            min_df=trial.suggest_int("min_df", 1, 3),
        )
        return cross_val_score(pipe, X_train, y_train, cv=3, scoring="accuracy").mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    print(f"Best params: {study.best_params} (cv acc {study.best_value:.3f})")

    best = build_pipeline(
        C=study.best_params["C"],
        ngram_max=study.best_params["ngram_max"],
        min_df=study.best_params["min_df"],
    )
    best.fit(X_train, y_train)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": best, "X_test": X_test, "y_test": y_test}, MODEL_PATH)
    print(f"Saved -> {MODEL_PATH}")
    return MODEL_PATH


if __name__ == "__main__":
    train()
