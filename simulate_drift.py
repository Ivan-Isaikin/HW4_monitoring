"""Шаг 3: симуляция production-дрифта.

1) Ковариатный дрифт: age +5 лет (сдвиг распределения возраста).
2) Дрифт целевых классов: base rate bad меняется с ~0.30 до ~0.45
   (имитация ухудшения качества кредитного портфеля, например после рецессии).
   Для этого перебалансируем выборку по target с новым соотношением good/bad.
"""
import numpy as np
import pandas as pd

SEED = 7
NEW_BAD_RATE = 0.45


def main() -> None:
    rng = np.random.default_rng(SEED)
    ref = pd.read_parquet("data/current_baseline.parquet")  # чистый тестовый срез (baseline)

    cur = ref.copy()

    # --- 1) covariate drift: +5 лет к возрасту (плюс небольшой шум)
    cur["age"] = cur["age"].astype(float) + 5.0 + rng.normal(0, 1.0, len(cur))
    cur["age"] = cur["age"].clip(lower=18).round().astype(int)

    # --- 2) target drift: перебалансировка до нового base rate
    n_bad_target = int(round(len(cur) * NEW_BAD_RATE))
    bad_idx = cur.index[cur["target"] == 1]
    good_idx = cur.index[cur["target"] == 0]

    if n_bad_target > len(bad_idx):
        # досэмплируем 'bad' с заменой из имеющихся
        extra = rng.choice(bad_idx, size=n_bad_target - len(bad_idx), replace=True)
        keep_bad = np.concatenate([bad_idx.values, extra])
    else:
        keep_bad = rng.choice(bad_idx, size=n_bad_target, replace=False)
    keep_good = rng.choice(good_idx, size=len(cur) - n_bad_target, replace=False)

    keep = np.concatenate([keep_bad, keep_good])
    cur = cur.loc[keep].reset_index(drop=True)

    print("REFERENCE (baseline test):")
    print(f"  n={len(ref)}, bad_rate={ref['target'].mean():.3f}, "
          f"age_mean={ref['age'].astype(float).mean():.1f}, age_std={ref['age'].astype(float).std():.1f}")
    print("CURRENT (drifted prod):")
    print(f"  n={len(cur)}, bad_rate={cur['target'].mean():.3f}, "
          f"age_mean={cur['age'].astype(float).mean():.1f}, age_std={cur['age'].astype(float).std():.1f}")
    print("delta age:", cur["age"].astype(float).mean() - ref["age"].astype(float).mean())

    cur.to_parquet("data/current_drifted.parquet")
    print("saved -> data/current_drifted.parquet")


if __name__ == "__main__":
    main()
