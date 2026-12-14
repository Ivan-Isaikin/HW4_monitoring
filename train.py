"""Шаг 2: обучение CatBoost на credit-g (таргет bad=1)."""
import json

import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

SEED = 42
TARGET = "class"
# personal_status не используем — он дублирует sex/marital (иначе утечка protected-признака)
DROP = [TARGET, "personal_status"]


def main() -> None:
    df = pd.read_parquet("data/credit_g.parquet")
    df["target"] = (df[TARGET] == "bad").astype(int)  # позитивный класс = дефолт
    features = [c for c in df.columns if c not in DROP + ["target"]]
    cat_features = [c for c in features if str(df[c].dtype) == "category"] + ["sex", "marital_status"]

    X = df[features].copy()
    y = df["target"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y
    )

    model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.06,
        depth=6,
        colsample_bylevel=0.8,
        eval_metric="F1",
        random_seed=SEED,
        verbose=100,
        early_stopping_rounds=50,
    )
    train_pool = Pool(X_tr, y_tr, cat_features=cat_features)
    test_pool = Pool(X_te, y_te, cat_features=cat_features)
    model.fit(train_pool, eval_set=test_pool, use_best_model=True)

    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "f1": float(f1_score(y_te, pred)),
        "precision": float(precision_score(y_te, pred)),
        "recall": float(recall_score(y_te, pred)),
        "accuracy": float(accuracy_score(y_te, pred)),
        "roc_auc": float(roc_auc_score(y_te, proba)),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "base_rate_test": float(y_te.mean()),
    }
    print(json.dumps(metrics, indent=2))

    model.save_model("model/catboost_credit_g.cbm")
    meta = {
        "features": features,
        "cat_features": cat_features,
        "metrics": metrics,
        "seed": SEED,
    }
    with open("model/meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    # Сохраняем reference-данные для evidently (train и test как baseline)
    X_tr.assign(target=y_tr).to_parquet("data/reference.parquet")
    X_te.assign(target=y_te).to_parquet("data/current_baseline.parquet")
    print("saved: model/, data/reference.parquet, data/current_baseline.parquet")


if __name__ == "__main__":
    main()
