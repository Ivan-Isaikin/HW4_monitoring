<<<<<<< HEAD
# HW4_monitoring
Практическое задание № 4 - система мониторинга
=======
# ML Monitoring: credit-g (CatBoost + Evidently + Fairness + Prometheus)

Пайплайн из 6 шагов.

## Запуск
```bash
pip install -r requirements.txt
python train.py              # шаг 1-2: датасет sklearn fetch_openml('credit-g'), CatBoost
python simulate_drift.py     # шаг 3: drifted-выборка (age +5, bad_rate 0.30 -> 0.45)
python monitor_evidently.py  # шаги 4-5: evidently drift + fairlearn fairness по sex -> reports/results.json
python exporter.py &         # шаг 6a: метрики на http://localhost:9200/metrics
prometheus --config.file=prometheus.yml   # шаг 6b: скрейп + алерты (:9090)
```

## Результаты
- **Дрифт (evidently)**: обнаружен в `age` (p=5e-06), `target` (p=1.5e-04), плюс `checking_status`, `housing` (побочный эффект ресемплинга). 4/23 колонок = 17.4%.
- **Качество на drifted**: F1=0.601 (baseline 0.609), ROC-AUC 0.804→0.784.
- **Fairness по sex (drifted)**: demographic parity ratio=0.701 (<0.8 — нарушение правила 4/5), equalized odds diff=0.136; selection rate female=0.321 vs male=0.225. Дрифт усилил диспаритет (baseline DPR был 0.731).
- **Prometheus**: экспортёр отдаёт `creditg_f1`, `creditg_drift_*`, `creditg_fairness_*`; `alerts.yml` — 7 правил (проверены `promtool check rules`). Живая проверка: при текущих значениях firing `CreditGTargetDrift` (critical), `CreditGDataDrift` (warning); pending fairness-алерты.

## Файлы
| файл | назначение |
|---|---|
| train.py | шаг 1-2: данные + CatBoost (sex/marital_status деривятся из personal_status) |
| simulate_drift.py | шаг 3: age+5, ресемплинг до bad_rate=0.45 |
| monitor_evidently.py | шаги 4-5: DataDriftTable/ColumnDriftMetric + fairlearn MetricFrame |
| exporter.py | шаг 6: prometheus_client pull-экспортёр (:9200) |
| prometheus.yml | шаг 6: job на :9200 + rule_files |
| alerts.yml | шаг 6: 7 алертов (F1 low/degraded, data/target drift, DPR/equalized odds, exporter stale) |
| reports/ | HTML/JSON отчёты (в .gitignore, results.json коммитится) |
>>>>>>> origin/ml-monitoring-system-27816
