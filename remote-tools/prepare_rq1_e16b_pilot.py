#!/usr/bin/env python3
"""Freeze new Pilot data independently of model scoring."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from transformers import AutoTokenizer

import cegsp_rq1_e16_objective as e16

SEED = 20261130
SPLITS = ("pilot1", "pilot2", "pilot3", "validation")
PER_SOURCE = 64


def prepare(root, source, out, plan):
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "pilot_data_manifest.json"
    cap_path = out / "pilot_capability.jsonl.gz"
    old_path = source / "capability_data.jsonl.gz"
    lm_path = out / "wikitext_train_ids.npy"
    inputs = {"plan_sha256": e16.SHA(plan), "source_data_sha256": e16.SHA(old_path)}
    manifest = e16.read_json(manifest_path)
    if manifest:
        for key, value in {**inputs, "data_sha256": e16.SHA(cap_path),
                           "lm_ids_sha256": e16.SHA(lm_path)}.items():
            if manifest[key] != value:
                raise RuntimeError(f"Pilot data changed: {key}")
        return manifest
    old_manifest = e16.read_json(source / "capability_data_manifest.json")
    if inputs["source_data_sha256"] != old_manifest["data_sha256"]:
        raise RuntimeError("historical source data hash mismatch")
    audit = e16.read_json(root / "RQ1-LLAMA-PT2-PREP-20261127-42143/q0/FULL_PT2_Q0_AUDIT.json")
    tokenizer = AutoTokenizer.from_pretrained(audit["config"]["model"], use_fast=True, local_files_only=True)
    old = [r["example"] for r in e16.read_gzip_jsonl(old_path)]
    reserved_ids = {r["uid"] for r in old}
    reserved_questions = {r["question_sha256"] for r in old}
    old_boundary_mismatches = sum(
        tokenizer.encode(row["prompt"] + " " + choice, add_special_tokens=False) !=
        row["prefix_token_ids"] + ids
        for row in old for choice, ids in zip(row["choices"], row["choice_token_ids"])
    )
    blocked_q, blocked_full, overlap = e16.load_eval_text_hashes(out)
    if overlap["manifest_sha256"] != old_manifest["target_overlap_scan"]["manifest_sha256"]:
        raise RuntimeError("target dataset inventory changed since E16")
    if any(row["question_sha256"] in blocked_q or row["fingerprint"] in blocked_full for row in old):
        raise RuntimeError("historical capability data has exact target overlap")
    rows, datasets, candidate_counts = [], {}, {}
    for source_number, name in enumerate(e16.CAP_SOURCES):
        spec = old_manifest["sources"][name]
        dataset = e16.rows_from_dataset(spec["repo"], spec["config"])
        datasets[name] = {split: {"fingerprint": dataset[split]._fingerprint, "count": len(dataset[split])}
                          for split in ("train", "validation")}
        for split in ("train", "validation"):
            eligible = []
            for index, raw in enumerate(dataset[split]):
                item = e16.raw_choice_record(name, split, index, raw)
                question_hash = hashlib.sha256(e16.norm_text(item["question"]).encode()).hexdigest()
                if (question_hash in blocked_q or question_hash in reserved_questions
                        or item["fingerprint"] in blocked_full or item["uid"] in reserved_ids):
                    continue
                eligible.append({**item, "question_sha256": question_hash})
            candidate_counts[f"{name}/{split}"] = len(eligible)
            eligible.sort(key=lambda row: row["uid"])
            random.Random(SEED + 101 * source_number + (split == "validation")).shuffle(eligible)
            windows = SPLITS[:3] if split == "train" else SPLITS[3:]
            stream = iter(eligible)
            for window in windows:
                count = 0
                for item in stream:
                    if item["question_sha256"] in reserved_questions or item["uid"] in reserved_ids:
                        continue
                    reserved_questions.add(item["question_sha256"])
                    reserved_ids.add(item["uid"])
                    labels = [f"({chr(65 + k)}) {choice}" for k, choice in enumerate(item["choices"])]
                    item["prompt"] = "Question: " + item["question"] + "\nChoices:\n" + "\n".join(labels) + "\nAnswer:"
                    prefix = tokenizer.encode(item["prompt"], add_special_tokens=False)
                    item["prefix_token_ids"] = prefix
                    options = []
                    for choice in item["choices"]:
                        joint = tokenizer.encode(item["prompt"] + " " + choice, add_special_tokens=False)
                        if joint[:len(prefix)] != prefix or len(joint) <= len(prefix):
                            raise RuntimeError(f"Pilot token boundary mismatch: {item['uid']}")
                        options.append(joint[len(prefix):])
                    item["choice_token_ids"] = options
                    item["gold_answer_token_ids"] = options[item["gold"]]
                    e16.encode_cap_rows([item], tokenizer)
                    rows.append({"set": window, "example": item})
                    count += 1
                    if count == PER_SOURCE:
                        break
                if count != PER_SOURCE:
                    raise RuntimeError(f"insufficient new data for {name}/{window}")
        print("Pilot capability source prepared", name, flush=True)
    tmp = cap_path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", compresslevel=3) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(cap_path)
    raw = e16.orig.common.load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    words = e16.orig.common.joined_text(raw)
    tokens = tokenizer(words, add_special_tokens=False)["input_ids"]
    np.save(lm_path, np.asarray(tokens, dtype=np.int32), allow_pickle=False)
    manifest = {**inputs, "data_sha256": e16.SHA(cap_path), "lm_ids_sha256": e16.SHA(lm_path),
                "dataset_splits": datasets, "eligible_counts": candidate_counts, "seed": SEED,
                "window_counts": dict(Counter(row["set"] for row in rows)),
                "historical_boundary_mismatches": old_boundary_mismatches,
                "continuation_encoding": "joint prompt + one space + choice; score only verified suffix",
                "historical_exact_target_matches": 0,
                "target_overlap_scan_sha256": overlap["manifest_sha256"]}
    e16.atomic_json(manifest_path, manifest)
    print("Pilot data frozen", manifest["window_counts"], flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "out", "plan"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    prepare(args.root, args.source, args.out, args.plan)
