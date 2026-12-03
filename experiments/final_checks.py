"""Проверки формы кривых, размера окрестности, взаимодействия и переноса по годам.

Запуск: uv run python experiments/final_checks.py --jobs 4
Выход: агрегированные таблицы results/final_*.csv.
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xai_consistency import explain as E
from xai_consistency.data import CONTINUOUS, FEATURES_LOG, FEATURES_OTHER, build_features, load_table
from xai_consistency.metrics import bh_fdr, compare_curves, null_pvalues, top_k
from xai_consistency.models import fit_transform, make_model, make_pipeline
from xai_consistency.synthetic import make_synthetic


FRIENDS, LIKES = "vk_counter_friends", "vk_post_avg_likes"
MODELS = ("ridge", "rf", "hgb")
TRAITS = ("extra", "emo")
ITERATIONS = (50, 100, 150, 225, 300)
CONSTRAINTS = ("full", "additive", "pair")
HELDOUT_GROUPS = {
    "friends": [FRIENDS],
    "likes": [LIKES],
    "posts": [LIKES, "vk_post_avg_views", "vk_post_avg_reposts", "photo_per_post",
              "repost_share", "vk_counter_gifts"],
    "profile": ["profile_block", "personal_block", "has_relation"],
}


def fit_real(model, X, y, train, test, seed):
    pipe = make_pipeline(model, FEATURES_LOG, FEATURES_OTHER, random_state=seed)
    a, b = fit_transform(pipe, X.iloc[train], y[train], X.iloc[test])
    return pipe.named_steps["model"], a, b


def curves(X, y, train, test, trait, name, fold):
    model, a, b = fit_real(name, X, y, train, test, 100 + fold)
    grids = E.make_grids(b, CONTINUOUS)
    rng = np.random.default_rng(100 + fold)
    methods = {
        "pdp": E.partial_dependence(model, b, grids),
        "ale": E.accumulated_local_effects(model, b, grids),
        "shap": E.shap_values(model, name, a.iloc[rng.choice(len(a), 100, replace=False)], b, "test", grids),
    }
    rows = []
    for first, second in combinations(methods, 2):
        cmp = compare_curves(methods[first].curves, methods[second].curves)
        rows.extend(cmp.rename_axis("feature").reset_index().assign(trait=trait, model=name,
                        fold=fold, pair=f"{first}-{second}").to_dict("records"))
    return rows


def tuned_hgb(X, y, train, test, name, seed):
    fit, valid = train_test_split(train, test_size=0.2, random_state=4000 + seed)
    pipe = make_pipeline("hgb", FEATURES_LOG, FEATURES_OTHER, random_state=seed)
    prep = pipe.named_steps["prep"]
    names = list(prep.fit(X.iloc[fit]).get_feature_names_out())
    pair = {names.index(FRIENDS), names.index(LIKES)}
    constraints = {
        "full": None, "additive": "no_interactions",
        "pair": [pair, *[{i} for i in range(len(names)) if i not in pair]],
    }
    pipe.set_params(model__max_iter=max(ITERATIONS), model__interaction_cst=constraints[name])
    a, b = fit_transform(pipe, X.iloc[fit], y[fit], X.iloc[valid])
    model = pipe.named_steps["model"]
    scores = {i: r2_score(y[valid], prediction)
              for i, prediction in enumerate(model.staged_predict(b.to_numpy()), 1) if i in ITERATIONS}
    chosen = max(ITERATIONS, key=scores.get)
    pipe.set_params(model__max_iter=chosen)
    pipe.fit(X.iloc[train], y[train])
    return pipe.predict(X.iloc[test]), chosen


def constrained_score(X, y, train, test, trait, fold):
    rows = []
    for name in CONSTRAINTS:
        pred, chosen = tuned_hgb(X, y, train, test, name, 100 + fold)
        rows.append({"trait": trait, "fold": fold, "variant": name,
                     "iterations": chosen, "r2": r2_score(y[test], pred)})
    return rows


def heldout_years(X, y, train, test, trait):
    rng = np.random.default_rng(9001)
    boot = rng.integers(0, len(test), size=(2000, len(test)))
    y_holdout = y[test]
    sample_y = y_holdout[boot]
    ss = ((sample_y - sample_y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)

    def perf(pred):
        return 1 - ((sample_y - pred[boot]) ** 2).sum(axis=1) / ss

    rows = []
    for name in MODELS:
        model, _, z = fit_real(name, X, y, train, test, 0)
        pred = model.predict(z.to_numpy())
        pi = E.permutation_importance(model, z, y_holdout, 30, 9001,
                                     groups={f: [f] for f in (FRIENDS, LIKES)}).importance
        lo, hi = np.quantile(perf(pred), [0.025, 0.975])
        rows.append({"trait": trait, "type": "e3_model", "variant": name,
                     "n_train": len(train), "n_test": len(test), "r2": r2_score(y_holdout, pred),
                     "lower": lo, "upper": hi, **pi.to_dict()})

    predictions = {name: tuned_hgb(X, y, train, test, name, 0) for name in CONSTRAINTS}
    additive = predictions["additive"][0]
    for name, (pred, chosen) in predictions.items():
        diff = perf(pred) - perf(additive)
        lo, hi = np.quantile(diff, [0.025, 0.975])
        rows.append({"trait": trait, "type": "constraints", "variant": name,
                     "n_train": len(train), "n_test": len(test), "iterations": chosen,
                     "r2": r2_score(y_holdout, pred),
                     "delta_additive": r2_score(y_holdout, pred) - r2_score(y_holdout, additive),
                     "lower": lo, "upper": hi})
    return rows


def add_synth_row(rows, name, seed, level, radius, kernel, kind, importance):
    signal = ["x1", "x2"]
    noninteracting = ["x3", "x4"]
    noise = importance.drop(signal + noninteracting)
    scale = importance[noninteracting].mean()
    rows.append({"model": name, "seed": seed, "level": level, "radius": radius, "method": kind, "kernel": kernel,
                 "both_top4": set(signal) <= set(top_k(importance, 4)),
                 "interaction_rel_main": importance[signal].mean() / scale,
                 "noise_rel_main": noise.mean() / scale})


def heldout_groups(X, y, train, test, years, trait, name):
    model, _, z = fit_real(name, X, y, train, test, 0)
    holdout = y[test]
    matrix = z.to_numpy()
    baseline = np.square(holdout - model.predict(matrix))
    rng = np.random.default_rng(9002)
    year_rows = [np.flatnonzero(years[test] == year) for year in sorted(set(years[test]))]
    order = np.tile(np.arange(len(test)), (30, 1))
    for row in order:
        for idx in year_rows:
            row[idx] = rng.permutation(idx)
    boot = np.concatenate([rng.choice(idx, size=(2000, len(idx)), replace=True) for idx in year_rows], axis=1)
    sample_y = holdout[boot]
    var_boot = sample_y.var(axis=1)
    result = []
    for group, columns in HELDOUT_GROUPS.items():
        indices = z.columns.get_indexer(columns)
        changed = np.tile(matrix, (len(order), 1, 1))
        changed[:, :, indices] = matrix[order][:, :, indices]
        pred = model.predict(changed.reshape(-1, z.shape[1])).reshape(order.shape)
        loss = np.square(holdout - pred).mean(axis=0) - baseline
        lo, hi = np.quantile(loss[boot].mean(axis=1) / var_boot, [0.025, 0.975])
        result.append({"trait": trait, "model": name, "group": group,
                       "pi": loss.mean() / holdout.var(), "lower": lo, "upper": hi})
    return result


def neighborhoods(name, seed, level):
    syn = make_synthetic("interaction", r2=level, seed=seed)
    train, test = train_test_split(np.arange(len(syn.X)), test_size=0.2, random_state=seed)
    pipe = make_pipeline(name, other_cols=list(syn.X.columns), random_state=seed)
    a, b = fit_transform(pipe, syn.X.iloc[train], syn.y[train], syn.X.iloc[test])
    rng = np.random.default_rng(33000 + seed)
    b = b.iloc[np.sort(rng.choice(len(b), 48, replace=False))]
    model = pipe.named_steps["model"]
    z = b.to_numpy()
    d = a.shape[1]
    base = rng.normal(size=(len(z), 1024, d))
    base[:, 0] = 0
    std = a.std(ddof=0).to_numpy()
    rows = []
    shap = E.shap_values(model, name, a.iloc[rng.choice(len(a), 100, replace=False)], b, "test")
    add_synth_row(rows, name, seed, level, 0, "none", "shap", shap.importance)
    kernel_variance = (0.75 * np.sqrt(d)) ** 2
    fixed_weights = np.exp(-np.square(base).sum(axis=2) / (2 * kernel_variance))
    for radius in (0.25, 0.5, 1.0, 2.0):
        delta = radius * base
        points = z[:, None, :] + delta * std
        response = model.predict(points.reshape(-1, d)).reshape(len(z), -1)
        absolute_weights = np.exp(-np.square(delta).sum(axis=2) / (2 * kernel_variance))
        kernels = [("absolute", absolute_weights)]
        if radius != 1.0:
            kernels.append(("scaled", fixed_weights))
        for kernel, weights in kernels:
            coefs = np.asarray([Ridge(alpha=1).fit(dx, y, sample_weight=w).coef_
                                for dx, y, w in zip(delta, response, weights)])
            slopes = pd.Series(np.abs(coefs).mean(axis=0), index=b.columns)
            contrib = pd.Series(np.abs(coefs * (z - a.mean().to_numpy()) / std).mean(axis=0),
                                index=b.columns)
            add_synth_row(rows, name, seed, level, radius, kernel, "slopes", slopes)
            add_synth_row(rows, name, seed, level, radius, kernel, "contrib", contrib)
    return rows


def emotion_pi_batch(name, draws, train_y, test_y, z_train, z_test, perturbed, alpha):
    rows = []
    n, d = z_test.shape
    repeats = len(perturbed) // (n * d)
    baseline_and_permuted = np.concatenate([z_test.to_numpy(), perturbed])
    for draw in draws:
        rng = np.random.default_rng(10000 + draw)
        y_train = train_y if draw < 0 else rng.permutation(train_y)
        y_test = test_y if draw < 0 else rng.permutation(test_y)
        if name == "ridge":
            model = RidgeCV(alphas=[alpha])
        else:
            model = make_model(name, random_state=0)
        model.fit(z_train.to_numpy(), y_train)
        pred = model.predict(baseline_and_permuted)
        baseline = pred[:n]
        variants = pred[n:].reshape(d, repeats, n)
        denom = np.square(y_test - y_test.mean()).sum()
        baseline_loss = np.square(y_test - baseline).sum()
        pi = (np.square(y_test - variants).sum(axis=2).mean(axis=1) - baseline_loss) / denom
        rows.append({"model": name, "draw": draw, "r2": 1 - baseline_loss / denom,
                     **dict(zip(z_test.columns, pi))})
    return rows


def emotion_pi(X, y, output, n_draws, jobs):
    train, test = train_test_split(np.arange(len(X)), test_size=0.2, random_state=0)
    model, z_train, z_test = fit_real("ridge", X, y, train, test, 0)
    z = z_test.to_numpy()
    n, d = z.shape
    rng = np.random.default_rng(9200)
    perturbed = np.tile(z, (d, 5, 1, 1))
    for feature in range(d):
        for repeat in range(5):
            perturbed[feature, repeat, :, feature] = z[rng.permutation(n), feature]
    jobs_args = [(name, draws, y[train], y[test], z_train, z_test, perturbed.reshape(-1, d), model.alpha_)
                 for draws in np.array_split(np.arange(-1, n_draws), max(1, n_draws // 25)) for name in MODELS]
    result = save(output, "emo_pi", emotion_pi_batch, jobs_args, jobs)
    for name, group in result.groupby("model"):
        obs = group.loc[group.draw.eq(-1)].iloc[0]
        null = group.loc[group.draw.ge(0)]
        p = null_pvalues(obs[z_test.columns], null[z_test.columns])
        p_r2 = (1 + null.r2.ge(obs.r2).sum()) / (1 + len(null))
        print(name, f"R²={obs.r2:.4f}, p={p_r2:.4f}", bh_fdr(p).nsmallest(4).round(4).to_dict(), flush=True)


def save(output, suffix, method, tasks, jobs):
    data = pd.DataFrame(row for records in Parallel(n_jobs=jobs)(delayed(method)(*args) for args in tasks)
                        for row in records)
    data.to_csv(output / f"final_{suffix}.csv", index=False)
    print(f"{suffix}: {len(data)} агрегатов", flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--emotion-pi", action="store_true", help="Отдельная проверка PI на эмоциональности")
    checks.add_argument("--year-groups", action="store_true", help="Групповая PI на отложенных годах")
    checks.add_argument("--neighborhoods", action="store_true", help="Отдельная проверка радиуса LIME")
    checks.add_argument("--constraints", action="store_true", help="Отдельная проверка взаимодействий HGB")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    table = load_table()
    X = build_features(table)
    y = {trait: (table[trait].to_numpy() - table[trait].mean()) / table[trait].std(ddof=0)
         for trait in TRAITS}
    years = pd.to_datetime(table["completion_date"], unit="ms", utc=True).dt.year
    train_year = np.flatnonzero(years.eq(2022))
    test_year = np.flatnonzero(years.gt(2022))
    assert len(train_year) + len(test_year) == len(X) and len(test_year) > 0
    folds = list(RepeatedKFold(n_splits=5, n_repeats=5, random_state=0).split(X))
    if args.smoke:
        folds = folds[:2]
    output = ROOT / "results"
    if args.smoke:
        output = output / "final_checks_smoke"
    output.mkdir(exist_ok=True, parents=True)
    if args.emotion_pi:
        emotion_pi(X, y["emo"], output, 2 if args.smoke else 1000, args.jobs)
        return
    if args.year_groups:
        data = save(output, "year_groups", heldout_groups,
                    [(X, y[t], train_year, test_year, years.to_numpy(), t, m) for t in TRAITS for m in MODELS],
                    args.jobs)
        print(data.round(4).to_string(index=False), flush=True)
        return
    seeds = range(2 if args.smoke else 30)
    synth_jobs = [(m, s, l) for s in seeds for m in ("rf", "hgb") for l in (0.08, 0.20)]
    if args.neighborhoods:
        report_neighborhoods(output, synth_jobs, args.jobs)
        return
    cv_jobs = [(X, y[t], train, test, t, k) for k, (train, test) in enumerate(folds) for t in TRAITS]
    save(output, "years", heldout_years, [(X, y[t], train_year, test_year, t) for t in TRAITS], args.jobs)
    scores = save(output, "constraints", constrained_score, cv_jobs, args.jobs)
    wide = scores.pivot(index=["trait", "fold"], columns="variant", values="r2")
    print(wide.assign(full_delta=wide.full - wide.additive, pair_delta=wide.pair - wide.additive)
          .groupby(level="trait").mean().round(4).to_string(), flush=True)
    if args.constraints:
        return

    curve_jobs = [(X, y[t], train, test, t, m, k) for k, (train, test) in enumerate(folds)
                  for t in TRAITS for m in MODELS]
    shape = save(output, "curves", curves, curve_jobs, args.jobs)
    print(shape[shape.feature.isin([FRIENDS, LIKES])].groupby(["trait", "model", "feature", "pair"])
          .ccc.median().round(3).unstack("pair").to_string(), flush=True)

    report_neighborhoods(output, synth_jobs, args.jobs)


def report_neighborhoods(output, tasks, jobs):
    synth = save(output, "neighborhoods", neighborhoods, tasks, jobs)
    print(synth.groupby(["level", "model", "radius", "kernel", "method"])[
        ["both_top4", "interaction_rel_main", "noise_rel_main"]].mean().round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
