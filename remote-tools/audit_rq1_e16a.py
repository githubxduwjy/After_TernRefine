#!/usr/bin/env python3
"""Audit frozen E16-A selector scores and data without loading a model."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.source
    scores_file = source / "e16a_selector_scores.json"
    pool_file = source / "candidate_pool.json"
    cap_file = source / "capability_data.jsonl.gz"
    scores = json.loads(scores_file.read_text())
    pool = json.loads(pool_file.read_text())
    coverage = json.loads((source / "capability_data_manifest.json").read_text())
    analysis = json.loads((source / "stage1/stage1_analysis.json").read_text())
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (scores_file, pool_file, cap_file)}
    if (hashes[scores_file.name] != analysis["selector_scores_sha256"]
            or hashes[pool_file.name] != analysis["candidate_pool_sha256"]
            or hashes[cap_file.name] != coverage["data_sha256"]
            or set(scores) != set(pool["states"]) or len(scores) != 304
            or any(not math.isfinite(v[k]) for v in scores.values()
                   for k in ("cap_ce", "lm_nll"))):
        raise ValueError("frozen E16-A inputs do not match")
    sizes = {k: len(row["actions"]) for k, row in pool["states"].items()}
    ranking = sorted(scores, key=lambda k: (scores[k]["cap_ce"], sizes[k], k))
    distributions = defaultdict(list)
    for tag, row in scores.items():
        distributions[sizes[tag]].append(row["cap_ce"])
    counts, uids, fingerprints = defaultdict(Counter), set(), set()
    with gzip.open(cap_file, "rt") as handle:
        for line in handle:
            row = json.loads(line)
            item = row["example"]
            count = len(item["choices"])
            if (not 0 <= item["gold"] < count or count != len(item["choice_token_ids"])
                    or not all(item["choice_token_ids"])
                    or item["gold_answer_token_ids"] != item["choice_token_ids"][item["gold"]]
                    or item["uid"] in uids or item["fingerprint"] in fingerprints
                    or item["source_split"] != ("validation" if row["set"] == "selector" else "train")):
                raise ValueError(f"inconsistent capability item {item['uid']}")
            uids.add(item["uid"])
            fingerprints.add(item["fingerprint"])
            counts[row["set"]][item["source"]] += 1
    if len(counts) != 7 or any(len(c) != 4 or set(c.values()) != {64} for c in counts.values()):
        raise ValueError("capability data source imbalance")
    best, runner_up = ranking[:2]
    result = {
        "hashes": hashes, "selector_rows": len(scores), "source_counts": counts,
        "target_overlap_scan": coverage["target_overlap_scan"],
        "q0_cap_ce": scores[pool["q0"]]["cap_ce"],
        "best_cap_ce": scores[best]["cap_ce"],
        "best_minus_q0": scores[best]["cap_ce"] - scores[pool["q0"]]["cap_ce"],
        "runner_up_gap": scores[runner_up]["cap_ce"] - scores[best]["cap_ce"],
        "top10": [{"tag": k, "edits": sizes[k], "cap_ce": scores[k]["cap_ce"]} for k in ranking[:10]],
        "by_budget": [{"edits": n, "count": len(v), "min": min(v), "median": median(v), "max": max(v)}
                      for n, v in sorted(distributions.items())],
        "per_item_cap_ce_available": False,
        "stage1_cap_vs_q0": analysis["comparisons"]["capability_vs_q0"],
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
