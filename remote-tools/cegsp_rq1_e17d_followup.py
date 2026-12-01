#!/usr/bin/env python3
"""Bounded E17-D subset interaction and layer-30 arithmetic follow-up."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch
import torch.nn.functional as F

import cegsp_rq1_e17a as e17
import cegsp_rq1_e16_objective as e16
import cegsp_rq1_e17d as audit

DEVICE = e17.DEVICE


def atomic(path, payload):
    e16.atomic_json(path, payload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "pilot", "source", "e17a", "out", "plan"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    started = time.perf_counter()
    frozen_audit, frozen, historical, provenance = e17.read_inputs(args.root, args.pilot, args.source)
    endpoint_path = args.e17a / "pilot1_endpoints.json"
    endpoint_rows = e16.read_json(endpoint_path)["endpoints"]
    model, tokenizer, book = e17.load_model_and_book(frozen_audit, provenance["q0"])
    roles = audit.build_roles(book, endpoint_rows, historical["pilot1"])
    sequences, held = e17.load_windows(frozen_audit, frozen)

    mlp_actions = sorted(endpoint_rows["mlp_r128"]["actions"],
                         key=lambda a: (-float(a[6]), int(a[0]), str(a[1]), int(a[2]), int(a[3])))
    a3, a4 = mlp_actions[2], mlp_actions[3]
    candidates = [
        ("candidate3_only", [a3]),
        ("candidate4_only", [a4]),
        ("candidate3_plus_candidate4", [a3, a4]),
        ("prefix2_plus_candidate3", mlp_actions[:2] + [a3]),
        ("prefix2_plus_candidate4", mlp_actions[:2] + [a4]),
    ]
    adaptive_path = args.out / "subset_adaptive_followup.json"
    adaptive = e16.read_json(adaptive_path, {"rows": {}, "metadata": {
        "reason": "E17-D fixed prefix/complement experiment found prefix-2 finite, prefix-4 nonfinite, and complement-124 finite",
        "inputs": {"w2": 1, "c4": 0}, "new_gradients": False, "downstream_tasks": False,
    }})
    main_subset = e16.read_json(args.out / "subset_complement.json")
    reference = {}
    for name, actions in (("prefix2", mlp_actions[:2]), ("prefix4", mlp_actions[:4])):
        tag = book.register(actions, require_removal=True)
        ref = main_subset["rows"][tag]
        reference[name] = {"state_hash": tag, "changed": len(actions),
                           "finite": {k: v["logits"]["nonfinite"] == 0 for k, v in ref["sequences"].items()}}
    adaptive["metadata"]["reference_outcomes"] = reference
    for label, actions in candidates:
        tag = book.register(actions, require_removal=True)
        if tag not in adaptive["rows"]:
            adaptive["rows"][tag] = {"state_hash": tag, "changed": len(actions),
                                      "actions": actions, "sequences": {}}
        row = adaptive["rows"][tag]
        for corpus, index in (("w2", 1), ("c4", 0)):
            sequence_key = f"{corpus}/{index}"
            if sequence_key not in row["sequences"]:
                ids = held[corpus][index].to(DEVICE)
                with book.applied(tag, verify=True):
                    result = audit.probe_forward(model, ids)
                row["sequences"][sequence_key] = result
                atomic(adaptive_path, adaptive)
        adaptive["rows"][tag]["labels"] = sorted(set(adaptive["rows"][tag].get("labels", []) + [label]))
        atomic(adaptive_path, adaptive)
        row = adaptive["rows"][tag]
        print(f"E17D adaptive {label} n={len(actions)} "
              f"w2finite={row['sequences']['w2/1']['logits']['nonfinite']==0} "
              f"c4finite={row['sequences']['c4/0']['logits']['nonfinite']==0}", flush=True)

    arithmetic_path = args.out / "layer30_mlp_arithmetic.json"
    arithmetic = e16.read_json(arithmetic_path, {"rows": {}, "metadata": {
        "reason": "C4 witness already had one Inf at layer-30 down_proj input in the initial E17-D audit",
        "compute_dtype": "FP16 native plus FP32 diagnostic recomputation from captured FP16 projections",
        "downstream_tasks": False, "new_gradients": False,
    }})
    prefix4_tag = book.register(mlp_actions[:4], require_removal=True)
    prefix2_tag = book.register(mlp_actions[:2], require_removal=True)
    state_specs = {
        "q0": roles["q0"], "prefix2": prefix2_tag,
        "prefix4": prefix4_tag, "mlp_r128": roles["mlp_r128"],
        "full_r128": roles["full_r128"],
    }
    tests = [("q0", "w2", 0), ("prefix2", "w2", 1), ("prefix2", "c4", 0),
             ("prefix4", "w2", 1), ("prefix4", "c4", 0),
             ("mlp_r128", "w2", 1), ("mlp_r128", "c4", 0),
             ("full_r128", "w2", 1), ("full_r128", "c4", 0)]
    for state, corpus, index in tests:
        tag = state_specs[state]
        key = f"{state}/{corpus}/{index}"
        if key in arithmetic["rows"]:
            continue
        captures = {}
        target_names = {
            "model.layers.30.mlp.gate_proj": "gate",
            "model.layers.30.mlp.up_proj": "up",
            "model.layers.30.mlp.down_proj": "down",
        }
        handles = []
        for module_name, short in target_names.items():
            module = dict(model.named_modules())[module_name]

            def capture(_module, inputs, output, short=short):
                value = output[0] if isinstance(output, (tuple, list)) else output
                captures[short] = {"input": inputs[0].detach(), "output": value.detach()}

            handles.append(module.register_forward_hook(capture))
        try:
            ids = held[corpus][index].to(DEVICE)
            with book.applied(tag, verify=True):
                forward = audit.probe_forward(model, ids, local_fp32_down=True)
        finally:
            for handle in handles:
                handle.remove()

        gate = captures.get("gate", {}).get("output")
        up = captures.get("up", {}).get("output")
        down_input = captures.get("down", {}).get("input")
        products = None
        if gate is not None and up is not None:
            native_product = F.silu(gate) * up
            product_fp32 = F.silu(gate.float()) * up.float()
            products = {
                "gate_projection": audit.tensor_stats(gate),
                "up_projection": audit.tensor_stats(up),
                "native_fp16_silu_gate_times_up": audit.tensor_stats(native_product),
                "fp32_silu_gate_times_up_from_fp16_values": audit.tensor_stats(product_fp32),
                "fp32_product_values_above_fp16_max": int((product_fp32.abs() > 65504.0).sum()),
                "fp16_cast_inf_from_fp32_product": int(torch.isinf(product_fp32.to(torch.float16)).sum()),
                "native_product_equals_down_proj_input": bool(torch.equal(native_product, down_input)) if down_input is not None else None,
                "native_product_nonfinite_mask_matches_down_proj_input": bool(torch.equal(~torch.isfinite(native_product), ~torch.isfinite(down_input))) if down_input is not None else None,
            }
        arithmetic["rows"][key] = {
            "state_hash": tag, "corpus": corpus, "sequence_index": index,
            "sequence_sha256": e16.orig.fingerprint(ids.cpu()),
            "forward": forward, "layer30_mlp": products,
        }
        atomic(arithmetic_path, arithmetic)
        print(f"E17D arithmetic {key} "
              f"gate_up_inf={None if products is None else products['native_fp16_silu_gate_times_up']['inf']} "
              f"down_in_inf={None if products is None else products['native_product_nonfinite_mask_matches_down_proj_input']}",
              flush=True)

    atomic(args.out / "followup_profile.json", {
        "elapsed_seconds": time.perf_counter() - started,
        "gpu": torch.cuda.get_device_name(0),
        "runner_sha256": e16.SHA(Path(__file__)),
        "adaptive_states": len(adaptive["rows"]),
        "layer30_arithmetic_rows": len(arithmetic["rows"]),
    })
    print("E17D bounded follow-up complete", flush=True)


if __name__ == "__main__":
    main()
