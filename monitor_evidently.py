"""Шаги 4-5: evidently (детекция дрифта) + fairness по sex.

Отчеты:
- reports/drift_report.html/json : DataDriftTable (reference vs drifted current)
- reports/fairness_report.html   : HTML-отчет по fairness-метрикам (sex)
- reports/results.json           : машиночитаемые результаты для шага 6 (Prometheus)

Fairness считается через fairlearn.MetricFrame (evidently 0.7 убрал встроенные
fairness-метрики, поэтому считаем отдельно и рендерим сами).
"""
import json

import pandas as pd
from catboost import CatBoostClassifier, Pool
from evidently.legacy.pipeline.column_mapping import ColumnMapping
from evidently.legacy.metrics import ColumnDriftMetric, DataDriftTable
from evidently.legacy.report import Report
from fairlearn.metrics import (demographic_parity_ratio,
                               equalized_odds_difference, MetricFrame)
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

REPORTS = "reports"


import sys

def load():
    ref = pd.read_parquet("data/current_baseline.parquet")
    cur_path = sys.argv[1] if len(sys.argv) > 1 else "data/current_drifted.parquet"
    cur = pd.read_parquet(cur_path)
    meta = json.load(open("model/meta.json"))
    model = CatBoostClassifier()
    model.load_model("model/catboost_credit_g.cbm")
    return ref, cur, meta, model


def add_predictions(df, model, features, cat_features):
    proba = model.predict_proba(Pool(df[features], cat_features=cat_features))[:, 1]
    out = df.copy()
    out["prediction_probability"] = proba
    out["prediction"] = (proba >= 0.5).astype(int)
    return out


def fairness_by_sex(df: pd.DataFrame) -> dict:
    """Метрики fairness по защищенному признаку sex."""
    y, yhat, sex = df["target"], df["prediction"], df["sex"]
    sel = {
        "selection_rate": lambda yt, yp: float(yp.mean()),
        "accuracy": lambda yt, yp: float((yt == yp).mean()),
        "recall": lambda yt, yp: float(recall_score(yt, yp, zero_division=0)),
        "precision": lambda yt, yp: float(precision_score(yt, yp, zero_division=0)),
        "f1": lambda yt, yp: float(f1_score(yt, yp, zero_division=0)),
    }
    mf = MetricFrame(metrics=sel, y_true=y, y_pred=yhat, sensitive_features=sex)
    by_group = mf.by_group
    diffs = {c: (g.max() - g.min()) for c, g in by_group.items()}  # разница между группами
    return {
        "by_group": json.loads(by_group.to_json()),
        "demographic_parity_ratio": float(demographic_parity_ratio(y, yhat, sensitive_features=sex)),
        "equalized_odds_difference": float(equalized_odds_difference(y, yhat, sensitive_features=sex)),
        "selection_rate_diff": float(diffs["selection_rate"]),
        "f1_diff": float(diffs["f1"]),
    }


def fairness_html(ref_f: dict, cur_f: dict) -> str:
    parts = []
    for name, f in [("baseline (no drift)", ref_f), ("drifted prod", cur_f)]:
        g = pd.DataFrame(f["by_group"]).T
        parts.append(f"<h3>{name}</h3>{g.to_html()}")
        parts.append(
            f"<p>demand ratio (demographic parity) = <b>{f['demographic_parity_ratio']:.3f}</b>, "
            f"equalized odds diff = <b>{f['equalized_odds_difference']:.3f}</b>, "
            f"selection rate diff = <b>{f['selection_rate_diff']:.3f}</b></p>")
    return ("<html><head><meta charset='utf-8'><style>table{border-collapse:collapse}"
            "td,th{border:1px solid #999;padding:4px 8px}</style></head><body>"
            "<h2>Fairness по sex (позитивный класс = 'bad' / отказ в кредите)</h2>"
            + "".join(parts) + "</body></html>")


def main() -> None:
    ref, cur, meta, model = load()
    features, cat_features = meta["features"], meta["cat_features"]
    mapping = ColumnMapping(
        prediction="prediction",
        target="target",
        numerical_features=[f for f in features if f not in cat_features],
        categorical_features=cat_features,
    )
    ref_p = add_predictions(ref, model, features, cat_features)
    cur_p = add_predictions(cur, model, features, cat_features)

    # ---------- Шаг 4: DRIFT ----------
    report = Report(metrics=[
        DataDriftTable(),
        ColumnDriftMetric(column_name="age"),
        ColumnDriftMetric(column_name="credit_amount"),
        ColumnDriftMetric(column_name="target"),
    ])
    report.run(reference_data=ref_p, current_data=cur_p, column_mapping=mapping)
    report.save_html(f"{REPORTS}/drift_report.html")
    report.save_json(f"{REPORTS}/drift_report.json")

    ds = json.load(open(f"{REPORTS}/drift_report.json"))["metrics"][0]["result"]["drift_by_columns"]
    drifted_cols = [c for c, v in ds.items() if v.get("drift_detected")]
    drift_summary = {
        "n_columns_checked": len(ds),
        "n_drifted": len(drifted_cols),
        "share_drifted": round(len(drifted_cols) / max(len(ds), 1), 3),
        "drifted_columns": drifted_cols,
        "drift_score_age": ds.get("age", {}).get("drift_score"),
        "drift_detected_age": ds.get("age", {}).get("drift_detected"),
        "drift_score_target": ds.get("target", {}).get("drift_score"),
        "drift_detected_target": ds.get("target", {}).get("drift_detected"),
    }
    print("DRIFT:", json.dumps(drift_summary, indent=2, ensure_ascii=False))

    # ---------- Шаг 5: FAIRNESS по sex ----------
    f_ref = fairness_by_sex(ref_p)
    f_cur = fairness_by_sex(cur_p)
    print("\nFAIRNESS baseline:", json.dumps({k: v for k, v in f_ref.items() if k != "by_group"}, indent=2))
    print("FAIRNESS drifted :", json.dumps({k: v for k, v in f_cur.items() if k != "by_group"}, indent=2))
    print("\nBy group (drifted):")
    print(pd.DataFrame(f_cur["by_group"]).T.to_string())
    with open(f"{REPORTS}/fairness_report.html", "w") as fh:
        fh.write(fairness_html(f_ref, f_cur))

    # ---------- качество на drifted ----------
    q = {
        "f1": float(f1_score(cur_p["target"], cur_p["prediction"])),
        "precision": float(precision_score(cur_p["target"], cur_p["prediction"])),
        "recall": float(recall_score(cur_p["target"], cur_p["prediction"])),
        "roc_auc": float(roc_auc_score(cur_p["target"], cur_p["prediction_probability"])),
        "base_rate": float(cur_p["target"].mean()),
    }
    print("\nQUALITY on drifted:", q)

    results = {
        "drift": drift_summary,
        "fairness": {"baseline": f_ref, "drifted": f_cur},
        "quality_drifted": q,
        "baseline_f1_train_test": meta["metrics"]["f1"],
    }
    with open(f"{REPORTS}/results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nsaved -> {REPORTS}/drift_report.html, fairness_report.html, results.json")


if __name__ == "__main__":
    main()
