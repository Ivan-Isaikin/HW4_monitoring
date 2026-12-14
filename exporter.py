"""Шаг 6 (часть 1): экспорт метрик ML-мониторинга в Prometheus.

Простой pull-экспортёр на prometheus_client: читает reports/results.json
(результаты evidently + fairlearn) и отдаёт /metrics на :9200.

Метрики:
  creditg_f1                        gauge   F1 на drifted production-выборке
  creditg_precision / recall / roc_auc / base_rate
  creditg_baseline_f1               gauge   F1 baseline (train/test, без дрифта)
  creditg_drift_share               gauge   доля признаков с обнаруженным дрифтом
  creditg_drift_score{column=...}   gauge   drift p-value по колонкам (age, target)
  creditg_drift_detected{column=..} gauge   1/0 факт дрифта
  creditg_fairness_demographic_parity_ratio   gauge  (drifted)
  creditg_fairness_equalized_odds_difference  gauge  (drifted)
  creditg_fairness_selection_rate{group=...}  gauge  по группам sex
  creditg_metric_refresh_timestamp  gauge   когда последний раз перечитаны данные

Запуск:  python exporter.py            (по умолчанию порт 9200)
Проверка: curl -s localhost:9200/metrics | grep creditg
"""
import json
import os
import time

from prometheus_client import Gauge, start_http_server

RESULTS_PATH = os.environ.get("RESULTS_PATH", "reports/results.json")
PORT = int(os.environ.get("EXPORTER_PORT", "9200"))

F1 = Gauge("creditg_f1", "F1 score on current (drifted) production data")
PRECISION = Gauge("creditg_precision", "Precision on current production data")
RECALL = Gauge("creditg_recall", "Recall on current production data")
ROC_AUC = Gauge("creditg_roc_auc", "ROC-AUC on current production data")
BASE_RATE = Gauge("creditg_base_rate", "Positive-class rate in current production data")
BASELINE_F1 = Gauge("creditg_baseline_f1", "Baseline F1 (reference train/test split)")
DRIFT_SHARE = Gauge("creditg_drift_share", "Share of columns with detected drift")
DRIFT_SCORE = Gauge("creditg_drift_score", "Evidently drift p-value per column", ["column"])
DRIFT_DETECTED = Gauge("creditg_drift_detected", "Drift detected flag per column", ["column"])
DPR = Gauge("creditg_fairness_demographic_parity_ratio",
            "Demographic parity ratio (drifted, by sex)")
EOD = Gauge("creditg_fairness_equalized_odds_difference",
            "Equalized odds difference (drifted, by sex)")
SEL_RATE = Gauge("creditg_fairness_selection_rate",
                 "Selection rate by sex group (drifted)", ["group"])
F1_BY_GROUP = Gauge("creditg_fairness_f1_by_group",
                    "F1 by sex group (drifted)", ["group"])
REFRESH_TS = Gauge("creditg_metric_refresh_timestamp", "Unix time of last metrics reload")


def load_and_publish() -> None:
    with open(RESULTS_PATH) as f:
        r = json.load(f)

    q = r["quality_drifted"]
    F1.set(q["f1"])
    PRECISION.set(q["precision"])
    RECALL.set(q["recall"])
    ROC_AUC.set(q["roc_auc"])
    BASE_RATE.set(q["base_rate"])
    BASELINE_F1.set(r["baseline_f1_train_test"])

    d = r["drift"]
    DRIFT_SHARE.set(d["share_drifted"])
    for col in d["drifted_columns"]:
        DRIFT_DETECTED.labels(column=col).set(1)
    if d.get("drift_score_age") is not None:
        DRIFT_SCORE.labels(column="age").set(d["drift_score_age"])
        DRIFT_DETECTED.labels(column="age").set(int(bool(d["drift_detected_age"])))
    if d.get("drift_score_target") is not None:
        DRIFT_SCORE.labels(column="target").set(d["drift_score_target"])
        DRIFT_DETECTED.labels(column="target").set(int(bool(d["drift_detected_target"])))

    fc = r["fairness"]["drifted"]
    DPR.set(fc["demographic_parity_ratio"])
    EOD.set(fc["equalized_odds_difference"])
    # by_group сериализован как {metric: {group: value}} (MetricFrame.to_json)
    for metric, groups in fc["by_group"].items():
        for grp, val in groups.items():
            if metric == "selection_rate":
                SEL_RATE.labels(group=grp).set(val)
            elif metric == "f1":
                F1_BY_GROUP.labels(group=grp).set(val)

    REFRESH_TS.set(time.time())
    print(f"[exporter] published metrics from {RESULTS_PATH} at {time.strftime('%H:%M:%S')}")


def main() -> None:
    start_http_server(PORT)
    print(f"[exporter] listening on :{PORT}/metrics")
    while True:
        try:
            load_and_publish()
        except FileNotFoundError:
            print(f"[exporter] {RESULTS_PATH} not found yet, retrying in 10s")
        except Exception as e:  # noqa: BLE001
            print(f"[exporter] error: {e}")
        time.sleep(30)  # периодический рефреш: Prometheus скрейпит сам


if __name__ == "__main__":
    main()
