"""Step 8: score the held-out WMT20 set once with the settings frozen on WMT19.

Outputs (results/):
  test_scores.csv              per-segment scores of all four metrics
  test_correlations.csv        Pearson / Kendall per language pair + average
  test_bootstrap.csv           95% bootstrap intervals and paired differences
  test_lsh_seeds.csv           LSH-eBLEU with five different hyperplane draws
  test_efficiency.json         similarity computations, hash projections, timing
"""

import json
import time

import numpy as np
import pandas as pd

from baselines import score_split
from embeddings import Embedder, target_language
from evaluation import correlations
from soft_bleu import counts_exact, counts_lsh, hyperplanes, prepare, score


TEST_FILE = "data/processed/wmt20_test.csv"
PARAMS_FILE = "results/selected_params.json"
METRICS = ["bleu", "chrf", "soft_exact", "lsh_ebleu"]
LSH_SEEDS = [42, 43, 44, 45, 46]
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 0


def pearson_rows(x, y):
    """Pearson correlation of each row of x with the matching row of y."""
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    return (x * y).sum(axis=1) / np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))


def bootstrap(scored):
    """Paired bootstrap over segments within each language pair.

    Every resample uses the same segment indices for all metrics, so the
    differences between metrics are paired.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    per_pair = []

    for _, group in scored.groupby("lp"):
        idx = rng.integers(0, len(group), size=(BOOTSTRAP_SAMPLES, len(group)))
        human = group["score"].to_numpy()[idx]
        per_pair.append({m: pearson_rows(group[m].to_numpy()[idx], human) for m in METRICS})

    averages = {m: np.mean([p[m] for p in per_pair], axis=0) for m in METRICS}

    rows = []
    for m in METRICS:
        lo, hi = np.percentile(averages[m], [2.5, 97.5])
        rows.append({"comparison": m, "mean": averages[m].mean(), "ci_low": lo, "ci_high": hi,
                     "share_at_or_below_zero": np.nan})
    for other in ["bleu", "chrf", "soft_exact"]:
        diff = averages["lsh_ebleu"] - averages[other]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append({"comparison": f"lsh_ebleu - {other}", "mean": diff.mean(), "ci_low": lo,
                     "ci_high": hi, "share_at_or_below_zero": float((diff <= 0).mean())})
    return pd.DataFrame(rows)


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


if __name__ == "__main__":

    with open(PARAMS_FILE) as f:
        params = json.load(f)
    delta, k, L, seed = params["delta"], params["k"], params["L"], params["seed"]
    print(f"Frozen settings from WMT19: delta={delta}, k={k}, L={L}, seed={seed}")

    data = pd.read_csv(TEST_FILE)
    embedders = {lang: Embedder(lang) for lang in data["lp"].map(target_language).unique()}
    rows = list(zip(data["mt"], data["ref"], data["lp"]))

    # Baselines
    scored, baseline_seconds = timed(lambda: score_split(data))

    # Real metric, end to end (tokenise, embed, hash, match), timed
    exact_results, exact_seconds = timed(lambda: [
        score(mt, ref, embedders[target_language(lp)], delta) for mt, ref, lp in rows
    ])
    planes = hyperplanes(seed)
    lsh_results, lsh_seconds = timed(lambda: [
        score(mt, ref, embedders[target_language(lp)], delta, k=k, L=L, planes=planes)
        for mt, ref, lp in rows
    ])

    scored["soft_exact"] = [r[0] for r in exact_results]
    scored["lsh_ebleu"] = [r[0] for r in lsh_results]
    scored[["lp", "score"] + METRICS].to_csv("results/test_scores.csv", index=False)

    table = correlations(scored, METRICS)
    table.to_csv("results/test_correlations.csv", index=False)
    print(table.pivot(index="lp", columns="metric", values="pearson")[METRICS].round(3).to_string())

    boot = bootstrap(scored)
    boot.to_csv("results/test_bootstrap.csv", index=False)
    print(boot.round(4).to_string())

    # Sensitivity to the random hyperplanes
    seed_rows = []
    for s in LSH_SEEDS:
        segments = [prepare(mt, ref, embedders[target_language(lp)], hyperplanes(s))
                    for mt, ref, lp in rows]
        results = [counts_lsh(segment, delta, k, L) for segment in segments]
        avg = correlations(scored.assign(seeded=[r[0] for r in results]), ["seeded"])
        avg = avg[avg["lp"] == "avg"].iloc[0]
        seed_rows.append({"seed": s, "pearson": avg["pearson"], "kendall": avg["kendall"],
                          "similarity_computations": sum(r[1] for r in results)})
        if s == seed:
            exact_counts = [counts_exact(segment, delta) for segment in segments]
    seeds = pd.DataFrame(seed_rows)
    seeds.to_csv("results/test_lsh_seeds.csv", index=False)
    print(seeds.round(4).to_string())

    exact_sims = sum(r[1] for r in exact_results)
    lsh_sims = sum(r[1] for r in lsh_results)
    lsh_projections = sum(r[2] for r in lsh_results)
    efficiency = {
        "segments": len(rows),
        "exact": {"similarity_computations": exact_sims, "hash_projections": 0,
                  "total_dot_products": exact_sims, "seconds": exact_seconds},
        "lsh": {"similarity_computations": lsh_sims, "hash_projections": lsh_projections,
                "total_dot_products": lsh_sims + lsh_projections, "seconds": lsh_seconds},
        "similarity_fraction": lsh_sims / exact_sims,
        "baselines_seconds": baseline_seconds,
        "precomputed_path_agrees": bool(sum(r[1] for r in exact_counts) == exact_sims),
    }
    with open("results/test_efficiency.json", "w") as f:
        json.dump(efficiency, f, indent=2)
    print(json.dumps(efficiency, indent=2))
