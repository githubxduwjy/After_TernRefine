#!/usr/bin/env python3
"""E18-OPT Stage 1: controlled ternary occupancy intervention on OPT-350M.

The historical tau=.75 group codebooks/scales are frozen. Only ternary symbol
assignment changes for tau=.60/.90. New gradients are computed once per new
Q0 and atomically cached before any endpoint scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

import cegsp_rq1_e01_occupancy_opt350m as e01
import cegsp_rq1_e01_heldout_opt350m as e01_heldout
import cegsp_q2_equal_budget_opt350m_a100 as common


MODEL = "facebook/opt-350m"
GROUP_SIZE = 128
LAYERS = 24
TAUS = (0.60, 0.90)
BUDGETS = (8, 32)
SEED = 20261126
EXPECTED_Q0 = "7dedd8cc3e1cdb446ee5584bde49da1fd6c3095c9c40a13a5e4e96c1e561c001"
EXPECTED_TRAIN_FIT0 = "ecbdb1d2f34f498109e6c57ea484693390821c3bbca0b3c624b026b834a0fc60"
EXPECTED_SELECTION = "8ac43ac3bd10729da3376a1a8028f6874149d923c34b1424ea00f0838b019666"
EXPECTED_W2 = "d3274775aaa04e6993f59bda4daebabf40b41868fa3ee5b0ecbfff658129f9ba"
EXPECTED_C4 = "fe9186e8e1e89c62594edc9c1fbac0e543c93360d23bc8193454d86018bf2eff"
Q0_RELATIVE_NLL_STOP = 0.10
OCCUPANCY_MIN_GAP = 0.05
PRACTICAL_D_SHIFT = 0.01

E01_DIR = Path("/root/CEGSP/results/remote-runs/RQ1-E01-OPT350M-20261126-42087")
E01_HELD_DIR = Path("/root/CEGSP/results/remote-runs/RQ1-E01-HELDOUT-OPT350M-20261126-42087-r2")
E05_MANIFEST = Path("/root/CEGSP/results/remote-runs/RQ1-E05-OPT350M-20261126-42034/manifest.json")


def progress(message: str):
    print(f"[E18-OPT {time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    return parser.parse_args()


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def atomic_torch_save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_tensor(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def qweight_hash(weights) -> str:
    h = hashlib.sha256()
    for layer in sorted(weights):
        for key in ("q", "k"):
            h.update(f"L{layer}.{key}".encode())
            h.update(weights[layer][key].contiguous().numpy().tobytes())
    return h.hexdigest()


def codebook_hash(codes) -> str:
    h = hashlib.sha256()
    for layer in sorted(codes):
        for key in ("q", "k"):
            code = codes[layer][key]
            h.update(f"L{layer}.{key}".encode())
            h.update(code.mu.contiguous().numpy().tobytes())
            h.update(code.alpha.contiguous().numpy().tobytes())
    return h.hexdigest()


def gradient_hash(grads) -> str:
    h = hashlib.sha256()
    for layer in sorted(grads):
        for key in ("q", "k"):
            h.update(f"L{layer}.{key}".encode())
            h.update(grads[layer][key].contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def assign_fixed_codebook(base_codes, tau: float):
    """Change T only; preserve every historical group mu/alpha exactly."""
    result = {}
    for layer, modules in base_codes.items():
        result[layer] = {}
        for key, code in modules.items():
            valid = code.valid
            count = valid.sum(dim=-1, keepdim=True).clamp_min(1).float()
            centered = (code.fp_padded - code.mu) * valid.float()
            threshold = float(tau) * centered.abs().sum(dim=-1, keepdim=True) / count
            state = torch.zeros_like(code.T, dtype=torch.int8)
            state[(centered > threshold) & valid] = 1
            state[(centered < -threshold) & valid] = -1
            result[layer][key] = type(code)(
                code.mu.clone(), code.alpha.clone(), state, code.valid.clone(),
                tuple(code.original_shape), int(code.group_size), code.fp_padded.clone(),
            )
    return result


def q0_states(codes):
    return {layer: {key: code.T.clone() for key, code in modules.items()}
            for layer, modules in codes.items()}


def occupancy_summary(codes, states):
    total_valid = total_nonzero = total_effective = effective_nonzero = 0
    by_projection = {"q": {"valid": 0, "nonzero": 0, "effective": 0, "effective_nonzero": 0},
                     "k": {"valid": 0, "nonzero": 0, "effective": 0, "effective_nonzero": 0}}
    for layer in sorted(codes):
        for key in ("q", "k"):
            code, state = codes[layer][key], states[layer][key]
            valid = code.valid
            effective = valid & (code.alpha.expand_as(state) > 0)
            valid_n = int(valid.sum().item())
            nonzero_n = int(((state != 0) & valid).sum().item())
            effective_n = int(effective.sum().item())
            effective_nonzero_n = int(((state != 0) & effective).sum().item())
            row = by_projection[key]
            row["valid"] += valid_n
            row["nonzero"] += nonzero_n
            row["effective"] += effective_n
            row["effective_nonzero"] += effective_nonzero_n
            total_valid += valid_n
            total_nonzero += nonzero_n
            total_effective += effective_n
            effective_nonzero += effective_nonzero_n
    return {
        "nominal_nonzero_codes": total_nonzero,
        "valid_coordinates": total_valid,
        "nominal_occupancy": total_nonzero / total_valid,
        "effective_nonzero_codes_alpha_positive": effective_nonzero,
        "effective_coordinates_alpha_positive": total_effective,
        "effective_occupancy": effective_nonzero / total_effective if total_effective else 0.0,
        "by_projection": {
            key: {
                **row,
                "nominal_occupancy": row["nonzero"] / row["valid"] if row["valid"] else 0.0,
                "effective_occupancy": row["effective_nonzero"] / row["effective"] if row["effective"] else 0.0,
            }
            for key, row in by_projection.items()
        },
    }


@torch.no_grad()
def evaluate_nll_finite(model, batches, device):
    """Token-weighted NLL matching E01's equal-length held-out batches."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    all_logits_finite = True
    for batch in batches:
        x = batch[:, :-1].to(device, non_blocking=True)
        y = batch[:, 1:].to(device, non_blocking=True)
        logits = model(input_ids=x, use_cache=False).logits.float()
        all_logits_finite = all_logits_finite and bool(torch.isfinite(logits).all().item())
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_tokens += int(y.numel())
    if total_tokens == 0:
        raise RuntimeError("empty evaluation split")
    nll = total_loss / total_tokens
    return {"nll": nll, "target_tokens": total_tokens,
            "finite_logits": all_logits_finite, "finite_nll": math.isfinite(nll)}


def build_c4_batches(tokenizer, rows_path: Path, batch_size=16, seq_len=128, batches=128):
    needed = batches * batch_size * (seq_len + 1)
    token_chunks = []
    token_count = 0
    row_count = 0
    with rows_path.open() as f:
        for line in f:
            row = json.loads(line)
            text = row.get("text", "")
            if not isinstance(text, str) or not text.strip():
                continue
            ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].cpu()
            if ids.numel():
                token_chunks.append(ids)
                token_count += int(ids.numel())
            row_count += 1
            if token_count >= needed:
                break
    if token_count < needed:
        raise RuntimeError(f"cached C4 rows contain {token_count} tokens, need {needed}")
    all_ids = torch.cat(token_chunks, dim=0)[:needed].contiguous()
    rows = all_ids.view(batches, batch_size, seq_len + 1)
    return [row.clone().contiguous() for row in rows.unbind(0)], {
        "dataset": "allenai/c4", "config": "en", "split": "validation",
        "source": str(rows_path), "source_rows_consumed": row_count,
        "batch_count": batches, "batch_size": batch_size, "sequence_length": seq_len,
        "target_tokens": batches * batch_size * seq_len,
        "token_ids_sha256": sha_tensor(all_ids),
    }


def save_gradient(path: Path, grads, q0_hash: str, fit_hash: str, fit_nll: float):
    digest = gradient_hash(grads)
    atomic_torch_save(path, {
        "q0_state_sha256": q0_hash,
        "fit0_token_ids_sha256": fit_hash,
        "gradient_sha256": digest,
        "backward_count": 1,
        "fit_nll_at_q0": float(fit_nll),
        "grads": grads,
    })
    return digest


def load_gradient(path: Path, q0_hash: str, fit_hash: str):
    pack = torch.load(path, map_location="cpu", weights_only=False)
    if pack.get("q0_state_sha256") != q0_hash or pack.get("fit0_token_ids_sha256") != fit_hash:
        raise RuntimeError(f"gradient cache provenance mismatch: {path}")
    if int(pack.get("backward_count", -1)) != 1:
        raise RuntimeError(f"unexpected gradient count in {path}")
    if gradient_hash(pack["grads"]) != pack.get("gradient_sha256"):
        raise RuntimeError(f"gradient cache SHA mismatch: {path}")
    return pack["grads"], float(pack["fit_nll_at_q0"]), pack["gradient_sha256"]


def stage2_gate(results):
    checks = []
    eligible = []
    for budget in BUDGETS:
        dvals = {}
        for corpus in ("wikitext2_test", "c4_validation"):
            add = {}
            rem = {}
            for tau in (0.60, 0.75, 0.90):
                rows = [r for r in results["endpoints"]
                        if abs(float(r["tau"]) - tau) < 1e-9
                        and int(r["budget_per_layer"]) == budget]
                if {r["method"] for r in rows} != {"qgp_addition_only", "qgp_removal_only"}:
                    raise RuntimeError(f"missing Stage 1 endpoints tau={tau}, B={budget}")
                add_row = next(r for r in rows if r["method"] == "qgp_addition_only")
                rem_row = next(r for r in rows if r["method"] == "qgp_removal_only")
                add[tau] = float(add_row["delta_heldout_nll"][corpus])
                rem[tau] = float(rem_row["delta_heldout_nll"][corpus])
            dvals[corpus] = {str(tau): rem[tau] - add[tau] for tau in (0.60, 0.75, 0.90)}
        shift_w2 = dvals["wikitext2_test"]["0.6"] - dvals["wikitext2_test"]["0.9"]
        shift_c4 = dvals["c4_validation"]["0.6"] - dvals["c4_validation"]["0.9"]
        consistent = shift_w2 * shift_c4 > 0
        passes = (consistent and abs(shift_w2) >= PRACTICAL_D_SHIFT
                  and abs(shift_c4) >= PRACTICAL_D_SHIFT)
        row = {"budget_per_layer": budget, "D_by_corpus": dvals,
               "D060_minus_D090": {"wikitext2_test": shift_w2,
                                   "c4_validation": shift_c4},
               "cross_corpus_direction_consistent": consistent,
               "passes_predeclared_stage2_signal_gate": passes}
        checks.append(row)
        if passes:
            eligible.append(row)
    return {
        "threshold": PRACTICAL_D_SHIFT,
        "interpretation": "A positive D favors Addition; a negative D favors Removal. This is a resource gate, not a significance test.",
        "by_budget": checks,
        "stage2_signal_gate_passed": bool(eligible),
        "eligible_budgets": [r["budget_per_layer"] for r in eligible],
    }


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("gradients", "patches", "states"):
        (run_dir / sub).mkdir(exist_ok=True)
    started = time.time()
    progress(f"starting Stage 1 in {run_dir}")
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(SEED)
    torch.manual_seed(SEED)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Stage 1 requires a CUDA BF16 GPU")
    device = torch.device("cuda:0")

    e01_result_path = E01_DIR / "result.json"
    e01_patch_path = E01_DIR / "sparse_patches.pt"
    e01_data_path = E01_DIR / "data_manifest.json"
    e01_held_path = E01_HELD_DIR / "result.json"
    c4_rows_path = E01_HELD_DIR / "c4_validation_rows.jsonl"
    required = [e01_result_path, e01_patch_path, e01_data_path, e01_held_path,
                c4_rows_path, E05_MANIFEST]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("required frozen E01/E05 cache missing: " + ", ".join(missing))
    input_hashes = {str(p): sha_file(p) for p in required}
    progress("frozen E01/E05 inputs found; validating hashes and token splits")
    provenance_path = run_dir / "provenance.json"
    provenance = {
        "experiment": "E18-OPT-Stage1-controlled-occupancy-direction",
        "registered_protocol": "E18-OPT-Stage1-v1",
        "runner_sha256": sha_file(Path(__file__)),
        "inputs": input_hashes,
        "remote_helpers": {
            "e01_runner": sha_file(Path(e01.__file__)),
            "e01_heldout_runner": sha_file(Path(e01_heldout.__file__)),
            "common": sha_file(Path(common.__file__)),
        },
    }
    if provenance_path.exists():
        old = json.loads(provenance_path.read_text())
        if old.get("inputs") != input_hashes or old.get("runner_sha256") != provenance["runner_sha256"]:
            raise RuntimeError("resume refused: runner or frozen input hashes changed")
    else:
        atomic_json(provenance_path, provenance)

    first_pass = json.loads(e01_result_path.read_text())
    first_held = json.loads(e01_held_path.read_text())
    first_manifest = json.loads(e01_data_path.read_text())
    e05_manifest = json.loads(E05_MANIFEST.read_text())
    patch_bundle = torch.load(e01_patch_path, map_location="cpu", weights_only=False)
    if first_pass.get("status") != "complete" or first_pass.get("endpoint_count") != 129:
        raise RuntimeError("E01 source selection is incomplete")
    if first_held.get("status") != "complete" or not first_held.get("finite"):
        raise RuntimeError("E01 held-out cache is incomplete or nonfinite")
    if first_pass.get("q0_state_sha256") != EXPECTED_Q0 or patch_bundle.get("q0_state_sha256") != EXPECTED_Q0:
        raise RuntimeError("frozen E01 Q0 state hash differs from preregistered source")
    if first_held.get("q0_state_sha256") != EXPECTED_Q0:
        raise RuntimeError("E01 held-out Q0 hash mismatch")
    if e05_manifest.get("e01_sparse_patches_sha256") != input_hashes[str(e01_patch_path)]:
        raise RuntimeError("E05/E01 sparse patch SHA mismatch")
    expected_c4_raw_sha = first_held.get("data", {}).get("c4_validation", {}).get("raw_rows_sha256")
    if sha_file(c4_rows_path) != expected_c4_raw_sha:
        raise RuntimeError("frozen C4 raw rows SHA mismatch")

    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True, local_files_only=True)
    data_args = SimpleNamespace(fit_sequences=16, selection_sequences=32,
                                batch_size=16, seq_len=128)
    fit_windows, selection, data_manifest = e01.load_registered_data(
        tokenizer, [0], data_args, run_dir
    )
    fit_hash = fit_windows["0"]["token_ids_sha256"]
    if fit_hash != EXPECTED_TRAIN_FIT0 or fit_hash != first_manifest["fit_windows"]["0"]["token_ids_sha256"]:
        raise RuntimeError("fit-0 token hash differs from historical E01")
    if data_manifest["selection_token_ids_sha256"] != EXPECTED_SELECTION:
        raise RuntimeError("selection token hash differs from historical E01")
    test_ds = common.load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    w2_text = e01_heldout.joined_text(test_ds)
    w2_batches, w2_meta = e01_heldout.make_test_batches(tokenizer, w2_text, 16, 128)
    if w2_meta["token_ids_sha256"] != EXPECTED_W2:
        raise RuntimeError("Wikitext-2 test token hash differs from historical held-out evaluation")
    c4_batches, c4_meta = build_c4_batches(tokenizer, c4_rows_path)
    if c4_meta["token_ids_sha256"] != EXPECTED_C4:
        raise RuntimeError("C4 token hash differs from historical held-out evaluation")
    token_manifest = {
        "fit0": {k: v for k, v in fit_windows["0"].items() if k != "batches"},
        "selection": {k: data_manifest[k] for k in ("selection_sequence_interval", "selection_target_tokens",
                                                      "selection_token_ids_sha256")},
        "wikitext2_test": w2_meta,
        "c4_validation": c4_meta,
        "c4_raw_rows_sha256": sha_file(c4_rows_path),
    }
    atomic_json(run_dir / "token_manifest.json", token_manifest)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    ).to(device).eval()
    progress(f"loaded {MODEL} on {torch.cuda.get_device_name(device)}; reconstructing historical tau=0.75 Q0")
    model.config.use_cache = False
    layers = list(range(len(common.get_decoder_layers(model))))
    if len(layers) != LAYERS:
        raise RuntimeError(f"expected {LAYERS} decoder layers, found {len(layers)}")
    fp_qk = common.snapshot_qk(model, layers)
    base_codes = {
        layer: {key: common.make_affine_code(fp_qk[layer][key], GROUP_SIZE, 0.75)
                for key in ("q", "k")}
        for layer in layers
    }
    base_states = q0_states(base_codes)
    base_hash = common.state_hash(base_codes, base_states)
    if base_hash != EXPECTED_Q0:
        raise RuntimeError(f"reconstructed tau=.75 Q0 hash mismatch: {base_hash}")
    common.apply_affine_patch(model, base_codes, base_states)
    base_deployed_hash = qweight_hash(common.snapshot_qk(model, layers))
    if base_deployed_hash != first_pass.get("q0_deployed_weight_sha256"):
        raise RuntimeError("reconstructed tau=.75 deployed Q0 weight hash differs from E01")
    base_codebook_hash = codebook_hash(base_codes)
    occ75 = occupancy_summary(base_codes, base_states)
    historical_q0 = {
        "tau": 0.75,
        "q0_state_sha256": base_hash,
        "deployed_q0_weight_sha256": base_deployed_hash,
        "codebook_sha256": base_codebook_hash,
        "occupancy": occ75,
        "selection_nll": float(first_pass["runs"][0]["endpoints"][0]["selection_nll"]),
        "wikitext2_test_nll": float(first_held["baseline_q0"]["wikitext2_test_nll"]),
        "c4_validation_nll": float(first_held["baseline_q0"]["c4_validation_nll"]),
        "source": "reused exact E01 Q0 cache; no re-evaluation",
    }

    codes_by_tau = {0.75: base_codes}
    states_by_tau = {0.75: base_states}
    occupancy = {0.75: occ75}
    for tau in TAUS:
        codes = assign_fixed_codebook(base_codes, tau)
        states = q0_states(codes)
        if codebook_hash(codes) != base_codebook_hash:
            raise RuntimeError(f"mu/alpha changed under controlled tau={tau}")
        codes_by_tau[tau] = codes
        states_by_tau[tau] = states
        occupancy[tau] = occupancy_summary(codes, states)
    if not torch.equal(assign_fixed_codebook(base_codes, 0.75)[0]["q"].T, base_codes[0]["q"].T):
        raise RuntimeError("tau=.75 assignment does not exactly reproduce historical codewords")
    occupancy_pass = (
        occupancy[0.60]["effective_occupancy"] > occ75["effective_occupancy"]
        > occupancy[0.90]["effective_occupancy"]
        and occupancy[0.60]["effective_occupancy"] - occupancy[0.90]["effective_occupancy"] >= OCCUPANCY_MIN_GAP
    )
    gate = {
        "status": "pending_q0_quality",
        "historical_q0_reconstruction_passed": True,
        "occupancy_by_tau": {str(k): occupancy[k] for k in (0.60, 0.75, 0.90)},
        "occupancy_effective_order_passed": bool(occupancy_pass),
        "occupancy_required_gap": OCCUPANCY_MIN_GAP,
        "occupancy_effective_gap": occupancy[0.60]["effective_occupancy"] - occupancy[0.90]["effective_occupancy"],
        "new_q0_quality_relative_increase_limit": Q0_RELATIVE_NLL_STOP,
    }
    atomic_json(run_dir / "stage1_gate.json", gate)
    if not occupancy_pass:
        gate["status"] = "STOP_OCCUPANCY_INTERVENTION_TOO_WEAK"
        atomic_json(run_dir / "stage1_gate.json", gate)
        atomic_json(run_dir / "phase_status.json", {"status": gate["status"], "new_gradients": 0})
        progress(f"stopped at occupancy gate: {gate['status']}")
        return

    # The Q0 gate is evaluated on both new initializers before any backward.
    q0_metrics = {}
    progress("occupancy gate passed; evaluating both new Q0 initializers on fit, selection, W2 and C4")
    fit_batches = fit_windows["0"]["batches"]
    for tau in TAUS:
        codes = codes_by_tau[tau]
        states = states_by_tau[tau]
        common.apply_affine_patch(model, codes, states)
        fit_metric = evaluate_nll_finite(model, fit_batches, device)
        selection_metric = evaluate_nll_finite(model, selection, device)
        w2_metric = evaluate_nll_finite(model, w2_batches, device)
        c4_metric = evaluate_nll_finite(model, c4_batches, device)
        row = {
            "tau": tau,
            "q0_state_sha256": common.state_hash(codes, states),
            "codebook_sha256": codebook_hash(codes),
            "occupancy": occupancy[tau],
            "fit0_nll": fit_metric,
            "selection_nll": selection_metric,
            "wikitext2_test": w2_metric,
            "c4_validation": c4_metric,
        }
        row["relative_q0_nll_increase"] = {
            "wikitext2_test": row["wikitext2_test"]["nll"] / historical_q0["wikitext2_test_nll"] - 1.0,
            "c4_validation": row["c4_validation"]["nll"] / historical_q0["c4_validation_nll"] - 1.0,
        }
        q0_metrics[tau] = row
        atomic_json(run_dir / f"states/q0_tau_{int(tau*100):03d}.json", row)
    q0_finite = all(
        r[split]["finite_logits"] and r[split]["finite_nll"]
        for r in q0_metrics.values() for split in ("wikitext2_test", "c4_validation")
    )
    q0_quality_pass = q0_finite and all(
        r["relative_q0_nll_increase"][split] <= Q0_RELATIVE_NLL_STOP
        for r in q0_metrics.values() for split in ("wikitext2_test", "c4_validation")
    )
    gate.update({
        "q0_metrics": {str(k): v for k, v in q0_metrics.items()},
        "q0_all_logits_and_nll_finite": q0_finite,
        "q0_quality_gate_passed": q0_quality_pass,
        "q0_quality_stop_limit": Q0_RELATIVE_NLL_STOP,
    })
    if not q0_quality_pass:
        gate["status"] = "STOP_Q0_QUALITY_OR_NUMERICAL_GATE"
        atomic_json(run_dir / "stage1_gate.json", gate)
        atomic_json(run_dir / "phase_status.json", {"status": gate["status"], "new_gradients": 0})
        progress(f"stopped at Q0 quality gate: {gate['status']}")
        return
    gate["status"] = "PASS_TO_GRADIENT_AND_ENDPOINT_STAGE"
    atomic_json(run_dir / "stage1_gate.json", gate)
    atomic_json(run_dir / "phase_status.json", {"status": gate["status"], "new_gradients": 0})

    new_endpoints = []
    new_gradient_count = 0
    gradient_metadata = {}
    q0_deployed_by_tau = {}
    for tau in TAUS:
        codes = codes_by_tau[tau]
        states = states_by_tau[tau]
        q0_hash = common.state_hash(codes, states)
        common.apply_affine_patch(model, codes, states)
        deployed = common.snapshot_qk(model, layers)
        q0_deployed_by_tau[tau] = deployed
        gradient_path = run_dir / f"gradients/gradient_tau_{int(tau*100):03d}.pt"
        attempt_path = run_dir / f"gradients/gradient_tau_{int(tau*100):03d}.attempt.json"
        computed_gradient = False
        if gradient_path.exists():
            grads, fit_nll, grad_sha = load_gradient(gradient_path, q0_hash, fit_hash)
            progress(f"reusing verified one-backward gradient cache for tau={tau:.2f}")
        else:
            if attempt_path.exists():
                raise RuntimeError(f"refusing to repeat a gradient with an unresolved attempt marker: {attempt_path}")
            atomic_json(attempt_path, {"tau": tau, "q0_state_sha256": q0_hash,
                                      "fit0_token_ids_sha256": fit_hash,
                                      "backward_attempt_started": True, "backward_count_reserved": 1})
            grads, fit_nll = e01.collect_one_qpoint_gradient(model, fit_batches[0], layers, device)
            grad_sha = save_gradient(gradient_path, grads, q0_hash, fit_hash, fit_nll)
            new_gradient_count += 1
            computed_gradient = True
            atomic_json(attempt_path, {"tau": tau, "q0_state_sha256": q0_hash,
                                      "fit0_token_ids_sha256": fit_hash,
                                      "backward_attempt_started": True, "backward_count": 1,
                                      "gradient_sha256": grad_sha, "cache_durable": True})
            progress(f"saved the single fit-0 backward for tau={tau:.2f}; gradient SHA {grad_sha}")
        gradient_metadata[str(tau)] = {
            "path": str(gradient_path), "gradient_file_sha256": sha_file(gradient_path),
            "gradient_sha256": grad_sha, "q0_state_sha256": q0_hash,
            "fit0_token_ids_sha256": fit_hash, "backward_count": 1,
            "created_this_invocation": computed_gradient,
        }
        if abs(fit_nll - q0_metrics[tau]["fit0_nll"]["nll"]) > 1e-4:
            raise RuntimeError(f"gradient fit loss differs from Q0 forward at tau={tau}")
        pools = e01.build_group_pools(codes, grads, layers)
        for budget in BUDGETS:
            for method, mode in (("qgp_addition_only", "addition"),
                                 ("qgp_removal_only", "removal")):
                key = f"tau_{int(tau*100):03d}_{method}_b{budget}"
                state_path = run_dir / f"states/{key}.json"
                patch_path = run_dir / f"patches/{key}.pt"
                actions = e01.qgp_actions(pools, mode, budget)
                endpoint_states = e01.build_states(codes, actions)
                endpoint_hash = common.state_hash(codes, endpoint_states)
                if state_path.exists():
                    row = json.loads(state_path.read_text())
                    if row.get("state_sha256") != endpoint_hash:
                        raise RuntimeError(f"cached endpoint hash changed for {key}")
                    if row.get("q0_state_sha256") != q0_hash or not patch_path.is_file():
                        raise RuntimeError(f"cached endpoint provenance/patch missing for {key}")
                    if not all(row.get("finite_logits", {}).get(corpus, False)
                               for corpus in ("wikitext2_test", "c4_validation")):
                        raise RuntimeError(f"cached endpoint has nonfinite/missing held-out metrics: {key}")
                    if "budget_per_layer" not in row:
                        row["budget_per_layer"] = budget
                        atomic_json(state_path, row)
                    new_endpoints.append(row)
                    progress(f"reusing completed endpoint {key}")
                    continue
                progress(f"building and evaluating endpoint {key}")
                base_selection = q0_metrics[tau]["selection_nll"]["nll"]
                summary = e01.summarize_endpoint(
                    model, device, codes, states, deployed, actions, endpoint_states,
                    method, budget, base_selection, selection, 0.0,
                )
                if summary["state_sha256"] != endpoint_hash:
                    raise RuntimeError(f"summary endpoint hash mismatch for {key}")
                w2_metric = evaluate_nll_finite(model, w2_batches, device)
                c4_metric = evaluate_nll_finite(model, c4_batches, device)
                if not w2_metric["finite_logits"] or not w2_metric["finite_nll"]:
                    raise RuntimeError(f"nonfinite BF16 W2 result for {key}")
                if not c4_metric["finite_logits"] or not c4_metric["finite_nll"]:
                    raise RuntimeError(f"nonfinite BF16 C4 result for {key}")
                row = {
                    **summary,
                    "tau": tau,
                    "budget_per_layer": budget,
                    "q0_state_sha256": q0_hash,
                    "q0_fit_nll": float(fit_nll),
                    "q0_selection_nll": base_selection,
                    "delta_selection_nll": float(summary["selection_nll"] - base_selection),
                    "heldout_nll": {"wikitext2_test": w2_metric["nll"],
                                    "c4_validation": c4_metric["nll"]},
                    "q0_heldout_nll": {
                        "wikitext2_test": q0_metrics[tau]["wikitext2_test"]["nll"],
                        "c4_validation": q0_metrics[tau]["c4_validation"]["nll"],
                    },
                    "delta_heldout_nll": {
                        "wikitext2_test": w2_metric["nll"] - q0_metrics[tau]["wikitext2_test"]["nll"],
                        "c4_validation": c4_metric["nll"] - q0_metrics[tau]["c4_validation"]["nll"],
                    },
                    "finite_logits": {"wikitext2_test": w2_metric["finite_logits"],
                                      "c4_validation": c4_metric["finite_logits"]},
                    "gradient_sha256": grad_sha,
                    "fit0_token_ids_sha256": fit_hash,
                    "heldout_token_ids_sha256": {"wikitext2_test": EXPECTED_W2, "c4_validation": EXPECTED_C4},
                }
                atomic_torch_save(patch_path, {
                    "q0_state_sha256": q0_hash,
                    "state_sha256": endpoint_hash,
                    "actions": actions,
                    "patch": e01.compress_patch(actions, codes),
                })
                atomic_json(state_path, row)
                new_endpoints.append(row)
                progress(f"completed endpoint {key}: W2 delta={row['delta_heldout_nll']['wikitext2_test']:.6f}, C4 delta={row['delta_heldout_nll']['c4_validation']:.6f}")
                atomic_json(run_dir / "phase_status.json", {
                    "status": "EVALUATING_NEW_TAU_ENDPOINTS",
                    "new_gradients": 2,
                    "completed_new_endpoints": len(new_endpoints),
                    "last_endpoint": key,
                })
        del pools, grads
        torch.cuda.empty_cache()

    # Fill only the two missing historical tau=.75/B8 W2/C4 NLL cache rows.
    historical_rows = []
    fit0 = first_pass["runs"][0]
    q0_baseline_nll = float(historical_q0["selection_nll"])
    old_b32 = {}
    for row in first_held["endpoints"]:
        if int(row["fit_sequence_offset"]) == 0 and int(row["budget_per_layer"]) == 32:
            old_b32[row["method"]] = row
    for method in ("qgp_addition_only", "qgp_removal_only"):
        old_selection = next(r for r in fit0["endpoints"] if r["method"] == method
                             and int(r["changed_coordinates_per_layer"]) == 8)
        key = f"tau_075_{method}_b8"
        state_path = run_dir / f"states/{key}.json"
        if state_path.exists():
            row = json.loads(state_path.read_text())
            historical_rows.append(row)
            continue
        progress(f"filling the one missing historical tau=0.75 B=8 held-out row: {method}")
        patch = patch_bundle["fit_windows"]["0"][f"{method}/b8"]
        states, changed = e01_heldout.reconstruct_patch(base_codes, base_states, patch)
        expected = int(old_selection["changed_coordinates"])
        expected_hash = old_selection["state_sha256"]
        if changed != expected or changed != GROUP_SIZE * 0 + LAYERS * 8:
            raise RuntimeError(f"historical tau=.75 B8 changed count mismatch for {method}")
        state_hash = common.state_hash(base_codes, states)
        if state_hash != expected_hash:
            raise RuntimeError(f"historical tau=.75 B8 state hash mismatch for {method}")
        common.apply_affine_patch(model, base_codes, states)
        w2_metric = evaluate_nll_finite(model, w2_batches, device)
        c4_metric = evaluate_nll_finite(model, c4_batches, device)
        if not all(x["finite_logits"] and x["finite_nll"] for x in (w2_metric, c4_metric)):
            raise RuntimeError(f"nonfinite historical tau=.75 B8 result for {method}")
        row = {
            "tau": 0.75, "method": method, "budget_per_layer": 8,
            "changed_coordinates": changed, "state_sha256": state_hash,
            "q0_state_sha256": EXPECTED_Q0,
            "selection_nll": float(old_selection["selection_nll"]),
            "delta_selection_nll": float(old_selection["selection_nll"] - q0_baseline_nll),
            "heldout_nll": {"wikitext2_test": w2_metric["nll"], "c4_validation": c4_metric["nll"]},
            "q0_heldout_nll": {"wikitext2_test": historical_q0["wikitext2_test_nll"],
                                "c4_validation": historical_q0["c4_validation_nll"]},
            "delta_heldout_nll": {
                "wikitext2_test": w2_metric["nll"] - historical_q0["wikitext2_test_nll"],
                "c4_validation": c4_metric["nll"] - historical_q0["c4_validation_nll"],
            },
            "finite_logits": {"wikitext2_test": w2_metric["finite_logits"],
                              "c4_validation": c4_metric["finite_logits"]},
            "source": "E01 frozen fit0 QGP patch; only missing W2/C4 held-out metrics computed",
            "heldout_token_ids_sha256": {"wikitext2_test": EXPECTED_W2, "c4_validation": EXPECTED_C4},
        }
        atomic_torch_save(run_dir / f"patches/{key}.pt", {
            "q0_state_sha256": EXPECTED_Q0, "state_sha256": state_hash, "patch": patch,
        })
        atomic_json(state_path, row)
        historical_rows.append(row)
    for method in ("qgp_addition_only", "qgp_removal_only"):
        row = old_b32.get(method)
        if row is None:
            raise RuntimeError(f"historical tau=.75 B32 held-out cache missing for {method}")
        old_selection = next(r for r in fit0["endpoints"] if r["method"] == method
                             and int(r["changed_coordinates_per_layer"]) == 32)
        historical_rows.append({
            "tau": 0.75, "method": method, "budget_per_layer": 32,
            "changed_coordinates": int(row["expected_changed_coordinates"]),
            "state_sha256": row["state_sha256"], "q0_state_sha256": EXPECTED_Q0,
            "selection_nll": float(old_selection["selection_nll"]),
            "delta_selection_nll": float(old_selection["delta_selection_nll_vs_q0"]),
            "heldout_nll": {"wikitext2_test": float(row["heldout_nll"]["wikitext2_test_nll"]),
                            "c4_validation": float(row["heldout_nll"]["c4_validation_nll"])},
            "q0_heldout_nll": historical_q0,
            "delta_heldout_nll": {
                "wikitext2_test": float(row["delta_heldout_nll_vs_q0"]["wikitext2_test_nll"]),
                "c4_validation": float(row["delta_heldout_nll_vs_q0"]["c4_validation_nll"]),
            },
            "finite_logits": {"wikitext2_test": True, "c4_validation": True},
            "source": "reused exact E01 full held-out result; no re-evaluation",
            "heldout_token_ids_sha256": {"wikitext2_test": EXPECTED_W2, "c4_validation": EXPECTED_C4},
        })

    endpoints = new_endpoints + historical_rows
    if len(endpoints) != 12:
        raise RuntimeError(f"expected 12 total endpoint records, found {len(endpoints)}")
    for tau in (0.60, 0.75, 0.90):
        for budget in BUDGETS:
            rows = [r for r in endpoints if abs(float(r["tau"]) - tau) < 1e-9
                    and int(r["budget_per_layer"]) == budget]
            if {r["method"] for r in rows} != {"qgp_addition_only", "qgp_removal_only"}:
                raise RuntimeError(f"incomplete tau={tau}, B={budget} direction pair")
    result = {
        "status": "complete",
        "experiment": "E18-OPT Stage 1",
        "model": MODEL,
        "quantization": {"group_size": GROUP_SIZE, "scope": "Q/K in all 24 decoder layers",
                         "compute_dtype": "BF16", "fixed_codebook_tau075": True,
                         "taus": [0.60, 0.75, 0.90], "budgets_per_layer": list(BUDGETS)},
        "q0": {"historical_tau075": historical_q0,
               "new_tau": {str(k): v for k, v in q0_metrics.items()}},
        "occupancy": {str(k): v for k, v in occupancy.items()},
        "new_gradients": {"count": 2, "per_tau": gradient_metadata},
        "endpoints": endpoints,
        "scope_limits": [
            "One fit-0 window and one fixed OPT-350M model; no independent-seed inference.",
            "W2/C4 are language-NLL diagnostics; no downstream task evaluation.",
            "Threshold intervention freezes tau=.75 mu/alpha; it is not a separately refitted production quantizer.",
            "Historical tau=.75/B32 results are reused; only missing tau=.75/B8 held-out NLL was computed.",
        ],
        "elapsed_seconds": time.time() - started,
        "gpu": torch.cuda.get_device_name(device),
        "runner_sha256": provenance["runner_sha256"],
    }
    result["decision_gate"] = stage2_gate(result)
    if result["decision_gate"]["stage2_signal_gate_passed"]:
        result["research_recommendation"] = "Stage 1 signal gate passed; prepare Stage 2 protocol separately. Stage 2 was not run."
    else:
        result["research_recommendation"] = "Stage 1 signal gate not met; stop E18-OPT here. Do not run Stage 2/3."
    atomic_json(run_dir / "stage1_results.json", result)
    atomic_json(run_dir / "phase_status.json", {
        "status": "COMPLETE_STAGE1",
        "new_gradients": 2,
        "new_tau_endpoints": len(new_endpoints),
        "historical_b8_cache_completions": 2,
        "historical_b32_reused": 2,
        "stage2_signal_gate_passed": result["decision_gate"]["stage2_signal_gate_passed"],
    })
    atomic_json(run_dir / "run_profile.json", {
        "elapsed_seconds": result["elapsed_seconds"],
        "gpu": result["gpu"],
        "new_gradients": 2,
        "new_tau_endpoints": len(new_endpoints),
        "cache_completion_endpoints": 2,
        "runner_sha256": result["runner_sha256"],
    })
    print(json.dumps({
        "status": result["status"],
        "new_gradients": result["new_gradients"]["count"],
        "new_tau_endpoints": len(new_endpoints),
        "stage2_signal_gate_passed": result["decision_gate"]["stage2_signal_gate_passed"],
        "recommendation": result["research_recommendation"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
