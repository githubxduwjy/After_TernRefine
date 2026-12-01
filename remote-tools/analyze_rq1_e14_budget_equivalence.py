"""Prove budget expansion leaves already measured E14 paths identical."""
import argparse
import json
from pathlib import Path

ARMS = ("static", "dynamic2", "dynamic4", "dynamic8")


def read(path):
    return json.loads(path.read_text())


def certify(root):
    bounds, curves = {}, {}
    for cohort in ("original", "new"):
        selected = read(root / cohort / "frozen_decisions.json")
        analysis = read(root / cohort / "analysis.json")
        bounds[cohort] = {}
        for fit, record in selected["fits"].items():
            row = {}
            for arm in ARMS:
                path = record["methods"][arm]
                if len(path["trials"]) != 16:
                    raise ValueError("explicit saturation proof requires full recorded path")
                row[arm] = max(len(selected["states"][trial["anchor"]]) + trial["radius"]
                               for trial in path["trials"])
            bounds[cohort][fit] = row
        if max(bound for v in bounds[cohort].values() for bound in v.values()) >= 256:
            raise ValueError("the bound does not rule out use of the cap")
        curves[cohort] = {str(budget): {arm: analysis["cohort"]["methods"][arm] for arm in ARMS}
                          for budget in (256, 512, 1024, 2048)}
    return {"status": "exact_path_equivalence_under_frozen_q0_start_protocol",
            "fresh_gpu_runs": 0, "maximum_possible_edits_by_trial": bounds, "curves": curves}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if not read(args.root / "advancement_gate.json")["advance"]:
        parser.error("E14-A gate is closed")
    print(json.dumps(certify(args.root), ensure_ascii=False, indent=2))
