#!/usr/bin/env python3
# Minimal evidence-shape check, not a scientific validity certification.
import json
import sys
from pathlib import Path

VALID = {"PROMISING", "NEGATIVE", "INCONCLUSIVE", "INVALID", "NOT_RUN"}
REQUIRED = ("status", "repo", "commit", "hypothesis", "primary_metric",
            "experiment_attempted", "commands", "evidence_paths",
            "limitations", "next_experiment")

def validate(obj, root: Path):
    errors = []
    for key in REQUIRED:
        if key not in obj:
            errors.append(f"missing {key}")
    if obj.get("status") not in VALID:
        errors.append("invalid status")
    if not isinstance(obj.get("experiment_attempted"), bool):
        errors.append("experiment_attempted must be boolean")
    if not isinstance(obj.get("commands"), list):
        errors.append("commands must be list")
    if not isinstance(obj.get("evidence_paths"), list):
        errors.append("evidence_paths must be list")
    elif any(not isinstance(x, str) for x in obj.get("evidence_paths")):
        errors.append("evidence_paths entries must be strings")
    if obj.get("status") in ("PROMISING", "NEGATIVE") and not obj.get("experiment_attempted"):
        errors.append("empirical outcomes require experiment_attempted=true")
    if obj.get("status") == "PROMISING" and not obj.get("baseline_comparable"):
        errors.append("PROMISING requires baseline_comparable=true")
    if obj.get("experiment_attempted") and not obj.get("evidence_paths"):
        errors.append("experiment_attempted requires evidence_paths")
    if obj.get("status") == "NOT_RUN" and obj.get("experiment_attempted"):
        errors.append("NOT_RUN contradicts experiment_attempted=true")
    # Paths are metadata only; do not read or run arbitrary files here.
    return errors

def main():
    if len(sys.argv) != 2:
        print("usage: python check_result.py path/to/result.json", file=sys.stderr)
        return 2
    target = Path(sys.argv[1])
    try:
        doc = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"invalid result.json: {exc}", file=sys.stderr)
        return 1
    errors = validate(doc, target.parent)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("Result JSON structure OK (not a claim of scientific validity).")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
