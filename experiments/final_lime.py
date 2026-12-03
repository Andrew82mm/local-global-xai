"""Дополнительные перестановочные проверки LIME. Хранит только агрегаты.

Запуск: uv run python experiments/final_lime.py --jobs 8
Проверка с 96 профилями: uv run python experiments/final_lime.py --mode sensitivity --jobs 5
Независимые перестановки CV: uv run python experiments/final_lime.py --mode cv-check --jobs 8
Короткий прогон: uv run python experiments/final_lime.py --jobs 2 --smoke
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.model_selection import RepeatedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xai_consistency.data import FEATURES_LOG, FEATURES_OTHER, load_real
from xai_consistency.explain import lime_values
from xai_consistency.metrics import bh_fdr, null_pvalues
from xai_consistency.models import make_model, make_pipeline


TRAITS = ("extra", "emo")
MODELS = ("rf", "hgb")
DEFAULT_BUDGET = (32, 768)
SENSITIVITY_BUDGET = (96, 1536)


def prepare_folds(n_profiles):
    X, extra = load_real("extra")
    _, emo = load_real("emo")
    scores = {trait: (y - y.mean()) / y.std() for trait, y in zip(TRAITS, (extra, emo))}
    indices = np.arange(len(X))
    splits = [train_test_split(indices, test_size=0.2, random_state=0)]
    splits += list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=0).split(X))
    folds = []
    for k, (train, test) in enumerate(splits):
        seed = 0 if k == 0 else 99 + k
        prep = make_pipeline("rf", FEATURES_LOG, FEATURES_OTHER).named_steps["prep"]
        columns = prep.fit(X.iloc[train]).get_feature_names_out()
        z_train = pd.DataFrame(prep.transform(X.iloc[train]), columns=columns)
        z_test = pd.DataFrame(prep.transform(X.iloc[test]), columns=columns)
        choose = np.random.default_rng(27000 + k).choice(len(test), n_profiles, replace=False)
        folds.append((train, test, z_train, z_test, np.sort(choose), seed))
    return scores, folds


def batch_for_model(trait, model_name, draws, score, folds, mode, neighbors):
    rows = []
    for draw in draws:
        if mode == "cv" and draw >= 0:
            # Одна перестановка полных баллов на повтор, общая для всех фолдов.
            cv_score = np.random.default_rng(62000 + draw).permutation(score)
        elif mode == "cv":
            cv_score = score
        for k, (train, test, z_train, z_test, choose, seed) in folds:
            if mode == "cv":
                train_y = cv_score[train]
            elif draw < 0:
                train_y = score[train]
            else:
                train_y = np.random.default_rng(10000 + draw).permutation(score[train])
            model = make_model(model_name, random_state=seed)
            model.fit(z_train.to_numpy(), train_y)
            fast = lime_values(model, z_train, z_test.iloc[choose], "test", seed, neighbors)
            row = {"trait": trait, "model": model_name, "draw": draw, "fold": k,
                   "median_local_r2": fast.info["local_r2"].median()}
            if mode != "cv":
                row.update(fast.importance.to_dict())
            if mode == "fixed" and draw in {-1, 0, 17, 59}:
                full = lime_values(model, z_train, z_test, "test", seed)
                row["full_rank_rho"] = spearmanr(full.importance, fast.importance).statistic
                row["full_median_local_r2"] = full.info["local_r2"].median()
            rows.append(row)
    return rows


def run(mode, n_draws, scores, folds, jobs, output, neighbors, traits=TRAITS, offset=0):
    draws = np.r_[-1, np.arange(offset, offset + n_draws)]
    chunks = np.array_split(draws, max(1, (n_draws + 24) // 25))
    if mode == "cv":
        fold_sets = [[(k, fold)] for k, fold in list(enumerate(folds))[1:]]
    else:
        fold_sets = [[(0, folds[0])]]
    tasks = [(trait, model, chunk, scores[trait], subset, mode, neighbors) for subset in fold_sets
             for chunk in chunks for trait in traits for model in MODELS]
    tables = []
    with Parallel(n_jobs=jobs, return_as="generator_unordered") as parallel:
        for i, result in enumerate(parallel(delayed(batch_for_model)(*task) for task in tasks), 1):
            tables.append(pd.DataFrame(result))
            if i % 10 == 0 or i == len(tasks):
                print(f"{mode}: {i}/{len(tasks)}", flush=True)
    result = pd.concat(tables, ignore_index=True).sort_values(["trait", "model", "draw", "fold"])
    result.to_csv(output, index=False)
    return result


def summarize_importance(result):
    columns = [name for name in result if name in FEATURES_LOG or name in FEATURES_OTHER]
    for (trait, model), group in result.groupby(["trait", "model"]):
        observed = group.loc[group.draw.eq(-1), columns].iloc[0]
        null = group.loc[group.draw.ge(0), columns]
        p = null_pvalues(observed, null)
        summary = pd.DataFrame({"p": p, "q": bh_fdr(p), "rank": observed.rank(ascending=False)})
        print(trait, model, "LIME:", summary.sort_values(["q", "rank"]).head(5).round(4).to_dict("index"))
        if "full_rank_rho" in group:
            columns_full = ["draw", "full_rank_rho", "median_local_r2", "full_median_local_r2"]
            print("  сопоставление с полным LIME:",
                  group.loc[group.full_rank_rho.notna(), columns_full].round(3).to_dict("records"))


def summarize_cv(result):
    means = result.groupby(["trait", "model", "draw"]).median_local_r2.mean()
    tests = []
    for (trait, model), group in means.groupby(level=["trait", "model"]):
        values = group.droplevel(["trait", "model"])
        observed, null = values.loc[-1], values.drop(-1)
        p = (1 + (null >= observed).sum()) / (len(null) + 1)
        tests.append({"trait": trait, "model": model, "observed": observed,
                      "null_mean": null.mean(), "null_max": null.max(), "p": p})
    summary = pd.DataFrame(tests)
    summary["q"] = bh_fdr(summary.p)
    print(summary.round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--mode", choices=("fixed", "cv", "cv-check", "sensitivity", "all"), default="all")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    profiles, neighbors = SENSITIVITY_BUDGET if args.mode == "sensitivity" else DEFAULT_BUDGET
    scores, folds = prepare_folds(profiles)
    if args.smoke:
        folds = folds[:3]
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    tag = "final_smoke" if args.smoke else "final"
    if args.mode in {"fixed", "all"}:
        summarize_importance(run("fixed", 2 if args.smoke else 1000, scores, folds, args.jobs,
                                 output / f"{tag}_lime_fixed.csv", neighbors))
    if args.mode in {"cv", "all"}:
        summarize_cv(run("cv", 2 if args.smoke else 39, scores, folds, args.jobs,
                         output / f"{tag}_lime_cv.csv", neighbors))
    if args.mode == "cv-check":
        summarize_cv(run("cv", 2 if args.smoke else 79, scores, folds, args.jobs,
                         output / f"{tag}_lime_cv_check.csv", neighbors, offset=1000))
    if args.mode == "sensitivity":
        summarize_importance(run("sensitivity", 2 if args.smoke else 1000, scores, folds, args.jobs,
                                 output / f"{tag}_lime_sensitivity.csv", neighbors, ("extra",)))


if __name__ == "__main__":
    main()
