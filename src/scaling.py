"""Where does LSH start to pay off? Cost of exact vs LSH matching on longer texts.

Consecutive WMT20 de-en segments are joined into longer "documents"
(m segments each), and both versions of the metric score them with the frozen
WMT19 settings. Hashing costs (c + r) * k * L projections per order, which grows
linearly, while all-pairs matching costs c * r, which grows quadratically, so
there is a length beyond which LSH needs fewer dot products in total.
"""

import json
import time

import numpy as np
import pandas as pd

from embeddings import Embedder
from soft_bleu import hyperplanes, score


TEST_FILE = "data/processed/wmt20_test.csv"
PARAMS_FILE = "results/selected_params.json"
LANGUAGE_PAIR = "de-en"
SEGMENTS_PER_DOCUMENT = [1, 2, 4, 8, 16, 32, 64, 128]
DOCUMENTS = 4


if __name__ == "__main__":

    with open(PARAMS_FILE) as f:
        params = json.load(f)
    delta, k, L = params["delta"], params["k"], params["L"]
    planes = hyperplanes(params["seed"])

    data = pd.read_csv(TEST_FILE)
    data = data[data["lp"] == LANGUAGE_PAIR].reset_index(drop=True)
    embedder = Embedder("en")

    rows = []
    for m in SEGMENTS_PER_DOCUMENT:
        for d in range(DOCUMENTS):
            chunk = data.iloc[d * m:(d + 1) * m]
            mt, ref = " ".join(chunk["mt"]), " ".join(chunk["ref"])

            start = time.perf_counter()
            exact_score, exact_sims, _ = score(mt, ref, embedder, delta)
            exact_seconds = time.perf_counter() - start

            start = time.perf_counter()
            lsh_score, lsh_sims, lsh_projections = score(mt, ref, embedder, delta, k=k, L=L, planes=planes)
            lsh_seconds = time.perf_counter() - start

            rows.append({
                "segments": m,
                "reference_words": len(ref.split()),
                "exact_dot_products": exact_sims,
                "lsh_similarity_computations": lsh_sims,
                "lsh_hash_projections": lsh_projections,
                "lsh_dot_products": lsh_sims + lsh_projections,
                "exact_seconds": exact_seconds,
                "lsh_seconds": lsh_seconds,
                "score_difference": abs(exact_score - lsh_score),
            })
        print(f"m={m:3d} done")

    per_document = pd.DataFrame(rows)
    summary = per_document.groupby("segments").mean().reset_index()
    summary["lsh_cost_ratio"] = summary["lsh_dot_products"] / summary["exact_dot_products"]
    summary.to_csv("results/scaling.csv", index=False)
    print(summary.round(3).to_string())
