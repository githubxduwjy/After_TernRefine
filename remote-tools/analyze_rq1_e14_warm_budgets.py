#!/usr/bin/env python3
"""Paired comparison of measured warm-start budget paths."""
import argparse
from pathlib import Path
from statistics import mean
import numpy as np
import cegsp_rq1_e14_gradient_audit as core

READ, WRITE, SHA = core.READ, core.WRITE, core.SHA


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("larger", type=Path)
    p.add_argument("earlier", type=Path)
    args = p.parse_args()
    roots = (args.larger, args.earlier)
    results, decisions = [], []
    for root in roots:
        result = READ(root / "analysis.json")
        if result["status"] != "complete" or result["decisions_sha256"] != SHA(root / "frozen_decisions.json"):
            raise RuntimeError("budget expansion input decisions do not match the analysis")
        results.append(result)
        decisions.append(READ(root / "frozen_decisions.json"))
    larger, earlier = decisions
    if any(larger[k] != earlier[k] for k in ("warm_source_sha256", "fit_hashes", "q0", "data",
                                              "evaluation_amendment_sha256")):
        raise RuntimeError("different budget experiment inputs")
    if larger["final_edit_budget"] != 2048:
        raise RuntimeError("unexpected expanded budget")
    if larger["extra_reuse_analysis_sha256"] != SHA(args.earlier / "analysis.json"):
        raise RuntimeError("base budget analysis differs from frozen input")
    fits = list(larger["fits"])
    bounds, comparisons = {}, {}
    task_sets = (("piqa", "arc_easy"), ("hellaswag", "winogrande"))
    for arm in ("static", "dynamic8"):
        path = [larger["fits"][i]["methods"][arm] for i in fits]
        bounds[arm] = [max(len(larger["states"][t["anchor"]]) + t["radius"] for t in r["trials"])
                       for r in path]
        counts, losses, held, samples = [], [], [], []
        for d, a, root in zip(decisions, results, roots):
            endpoints = [d["fits"][i]["methods"][arm] for i in fits]
            counts.append([r["edits"] for r in endpoints])
            losses.append([r["nll"] for r in endpoints])
            records = [a["states"][r["tag"]] for r in endpoints]
            held.append([s["holdout_nll"] for s in records])
            group = []
            for row in records:
                source = root / row["samples_file"]
                if SHA(source) != row["samples_sha256"]:
                    raise RuntimeError("wrong raw sample archive")
                group.append(core.read_sample_tasks(source))
            samples.append(group)
        comparisons[arm] = {
            "edit_counts_2048_then_256": counts,
            "same_validation_count": all(larger["fits"][i]["matched_fit_trials"]
                                         == earlier["fits"][i]["matched_fit_trials"] for i in fits),
            "selection_nll_delta": mean(x-y for x,y in zip(*losses)),
            "holdout_nll_delta": {k: mean(a[k]-b[k] for a,b in zip(*held)) for k in ("w2", "c4")},
            "downstream": {"/".join(tasks): core.orig.contrast.paired_contrast(
                *samples, tasks, np.random.default_rng(core.orig.SEED)) for tasks in task_sets},
        }
    matched_full = all(len(larger["fits"][i]["methods"][arm]["trials"]) == 16
                       for i in fits for arm in bounds)
    equivalent = matched_full and max(b for arr in bounds.values() for b in arr) <= 512
    WRITE(args.larger / "budget_comparison.json", {"status": "complete", "fits": fits,
          "measured_budgets": [256, 2048], "equivalent_2048_budgets": [512, 1024] if equivalent else [],
          "bounds_2048": bounds, "comparisons": comparisons})


if __name__ == "__main__":
    main()
