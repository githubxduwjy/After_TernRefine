#!/usr/bin/env python3
"""Profile TernRefine on a frozen, complete PT² Llama-2-7B Q0 state."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from transformers import set_seed

TERNREFINE_SRC = Path(__file__).resolve().parent.parent / "ternrefine_anonymous_code" / "src"
sys.path.insert(0, str(TERNREFINE_SRC))

from cegsp_p7_a100_scaling import AffineCode, AffineEdit, audit_all, build_top_candidates, changed_coordinates, collect_grads, get_decoder_layers, target_qk
from cegsp_p9s2_detached_pt2_plugin import official_metrics, restore_qk
from ternrefine.pt2_hba import GRID, apply_edit_list, candidate_manifest, cardinality_violations, select_prefix, state_hash, state_parity_gate
from ternrefine.large_model_affine import evaluate_nll
from ternrefine.pt2_sidecar import apply_ssr_codes, finite_metrics


GROUP_SIZE = 128
NSAMPLES = 128
SEQLEN = 2048
VAL_START = 1
VAL_SAMPLES = 16
FIT_INDEX = 0
TOP_K_PER_MODULE = 256


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def dataset_tree_manifest(root: Path) -> Dict[str, Any]:
    files = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        files.append({
            "relative_path": str(path.relative_to(root)),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return {"root": str(root), "files": files}


def same_dataset_tree(left: Dict[str, Any], right: Dict[str, Any]) -> bool:
    return left.get("files") == right.get("files")


def sha256_tensor(tensor: torch.Tensor) -> str:
    x = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(x.dtype).encode())
    h.update(str(tuple(x.shape)).encode())
    h.update(x.numpy().tobytes())
    return h.hexdigest()


def batches_hash(batches: Sequence[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for batch in batches:
        h.update(sha256_tensor(batch).encode())
    return h.hexdigest()


def module_by_name(layer: torch.nn.Module, name: str) -> torch.nn.Module:
    current = layer
    for part in name.split("."):
        current = getattr(current, part)
    return current


def load_compact_state_and_codes(
    model: torch.nn.Module,
    full_path: Path,
    fp_qk_path: Path,
    expected_rows: Sequence[Dict[str, Any]],
) -> tuple[Dict[int, Dict[str, AffineCode]], Dict[int, Dict[str, torch.Tensor]], Dict[int, Dict[str, torch.Tensor]], Dict[str, Any]]:
    payload = torch.load(full_path, map_location="cpu", weights_only=True)
    if payload.get("format") != "CEGSP_PT2_FULL_STATE_V3_COMPACT_NO_MASK":
        raise RuntimeError(f"unsupported checkpoint format: {payload.get('format')}")
    if payload.get("module_count") != 224 or payload.get("ternary_module_count") != 224 or payload.get("raw_module_count") != 0:
        raise RuntimeError("P0 checkpoint is not a complete 224/224 ternary state")
    fp_qk = torch.load(fp_qk_path, map_location="cpu", weights_only=True)
    if len(fp_qk) != 32 or any(sorted(fp_qk[layer]) != ["k", "q"] for layer in range(32)):
        raise RuntimeError("P0 FP reference file does not contain 64 Q/K tensors")

    expected = {row["module_id"]: row["checkpoint_reload_weight_sha256"] for row in expected_rows}
    model_layers = get_decoder_layers(model)
    codes: Dict[int, Dict[str, AffineCode]] = {}
    perms: Dict[int, Dict[str, torch.Tensor]] = {}
    qk_checkpoint: Dict[int, Dict[str, torch.Tensor]] = {}
    module_reload_rows = []
    for module_id, row in payload["modules"].items():
        layer_idx, name = int(row["layer"]), str(row["name"])
        module = module_by_name(model_layers[layer_idx], name)
        t = row["T"].to(torch.int8).contiguous()
        perm = row["perm"].to(torch.long).contiguous()
        shape = tuple(int(x) for x in row["original_shape"])
        if shape != tuple(module.weight.shape) or shape[1] % GROUP_SIZE:
            raise RuntimeError(f"checkpoint shape/group mismatch for {module_id}")
        q_perm = (row["mu"].float() + row["alpha"].float() * t.float()).view(shape[0], -1)
        q_original = q_perm[:, torch.argsort(perm)]
        module.weight.data.copy_(q_original.to(device=module.weight.device, dtype=module.weight.dtype))
        check_hash = sha256_tensor(module.weight)
        module_reload_rows.append({"module_id": module_id, "deployed_hash_match": check_hash == expected[module_id]})

        if name not in {"self_attn.q_proj", "self_attn.k_proj"}:
            continue
        key = "q" if name.endswith("q_proj") else "k"
        if row.get("encoding") != "affine_ternary" or row.get("group_size") != GROUP_SIZE:
            raise RuntimeError(f"unexpected Q/K encoding for {module_id}")
        # All Llama Q/K input columns are divisible by 128, so the validity
        # mask is exactly all true and is reconstructed without storing 1 GiB.
        valid = torch.ones_like(t, dtype=torch.bool)
        fp_original = fp_qk[layer_idx][key]
        fp_perm = fp_original[:, perm]
        fp_padded = fp_perm.float().contiguous().view(shape[0], shape[1] // GROUP_SIZE, GROUP_SIZE)
        code = AffineCode(
            mu=row["mu"].float().contiguous(),
            alpha=row["alpha"].float().contiguous(),
            T=t.view(shape[0], shape[1] // GROUP_SIZE, GROUP_SIZE),
            valid=valid.view(shape[0], shape[1] // GROUP_SIZE, GROUP_SIZE),
            original_shape=shape,
            group_size=GROUP_SIZE,
            fp_padded=fp_padded,
        )
        codes.setdefault(layer_idx, {})[key] = code
        perms.setdefault(layer_idx, {})[key] = perm
        qk_checkpoint.setdefault(layer_idx, {})[key] = module.weight.detach().cpu().clone()

    del fp_qk, payload
    gc.collect()
    if len(module_reload_rows) != 224 or sum(bool(row["deployed_hash_match"]) for row in module_reload_rows) != 224:
        raise RuntimeError("P1 checkpoint reload did not reproduce all 224 P0 module hashes")
    if len(codes) != 32 or any(sorted(codes[layer]) != ["k", "q"] for layer in range(32)):
        raise RuntimeError("P1 refinement scope must be exactly 64 Q/K modules")
    return codes, perms, qk_checkpoint, {
        "module_count": len(module_reload_rows),
        "exact_deployed_hash_match_count": sum(bool(row["deployed_hash_match"]) for row in module_reload_rows),
        "qk_module_count": sum(len(row) for row in codes.values()),
    }


def restore_full_state_weights(model: torch.nn.Module, full_path: Path, expected_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    payload = torch.load(full_path, map_location="cpu", weights_only=True)
    layers = get_decoder_layers(model)
    expected = {row["module_id"]: row["checkpoint_reload_weight_sha256"] for row in expected_rows}
    rows = []
    for module_id, row in payload["modules"].items():
        module = module_by_name(layers[int(row["layer"])], str(row["name"]))
        t = row["T"].float()
        q_perm = (row["mu"].float() + row["alpha"].float() * t).view(int(row["original_shape"][0]), -1)
        q_original = q_perm[:, torch.argsort(row["perm"].long())]
        module.weight.data.copy_(q_original.to(device=module.weight.device, dtype=module.weight.dtype))
        rows.append({"module_id": module_id, "hash_match": sha256_tensor(module.weight) == expected[module_id]})
    del payload
    gc.collect()
    return {
        "module_count": len(rows),
        "exact_hash_match_count": sum(bool(row["hash_match"]) for row in rows),
        "pass": len(rows) == 224 and all(bool(row["hash_match"]) for row in rows),
    }


def states_hash(states: Dict[int, Dict[str, torch.Tensor]]) -> str:
    h = hashlib.sha256()
    for layer in sorted(states):
        for key in sorted(states[layer]):
            h.update(f"{layer}:{key}".encode())
            h.update(sha256_tensor(states[layer][key]).encode())
    return h.hexdigest()


def memory_begin(device: torch.device) -> Dict[str, Any]:
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    sampler = HostRSSSampler()
    sampler.start()
    return {
        "started_at": time.perf_counter(),
        "start_allocated_bytes": torch.cuda.memory_allocated(device),
        "start_reserved_bytes": torch.cuda.memory_reserved(device),
        "host_start_bytes": sampler.start_bytes,
        "host_sampler": sampler,
    }


def memory_end(stage: str, mark: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    torch.cuda.synchronize(device)
    host_peak_bytes, host_end_bytes = mark["host_sampler"].finish()
    end_alloc = torch.cuda.memory_allocated(device)
    end_reserved = torch.cuda.memory_reserved(device)
    peak_alloc = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    gib = 1024 ** 3
    return {
        "stage": stage,
        "seconds": time.perf_counter() - mark["started_at"],
        "starting_allocated_gib": mark["start_allocated_bytes"] / gib,
        "starting_reserved_gib": mark["start_reserved_bytes"] / gib,
        "peak_allocated_gib": peak_alloc / gib,
        "peak_reserved_gib": peak_reserved / gib,
        "ending_allocated_gib": end_alloc / gib,
        "ending_reserved_gib": end_reserved / gib,
        "incremental_peak_allocated_gib": max(0, peak_alloc - mark["start_allocated_bytes"]) / gib,
        "incremental_peak_reserved_gib": max(0, peak_reserved - mark["start_reserved_bytes"]) / gib,
        "host_start_rss_gib": mark["host_start_bytes"] / gib,
        "host_peak_rss_gib": host_peak_bytes / gib,
        "host_end_rss_gib": host_end_bytes / gib,
        "host_incremental_peak_rss_gib": max(0, host_peak_bytes - mark["host_start_bytes"]) / gib,
    }


class HostRSSSampler:
    """Sample this process RSS during a stage using procfs; no extra dependency."""
    def __init__(self, interval_sec: float = 0.1) -> None:
        self.interval_sec = interval_sec
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.start_bytes = self.read_rss_bytes()
        self.peak_bytes = self.start_bytes

    @staticmethod
    def read_rss_bytes() -> int:
        try:
            resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
            return resident_pages * os.sysconf("SC_PAGE_SIZE")
        except Exception:
            return 0

    def _sample(self) -> None:
        while not self.stop_event.wait(self.interval_sec):
            self.peak_bytes = max(self.peak_bytes, self.read_rss_bytes())

    def start(self) -> None:
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def finish(self) -> tuple[int, int]:
        self.peak_bytes = max(self.peak_bytes, self.read_rss_bytes())
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        end_bytes = self.read_rss_bytes()
        self.peak_bytes = max(self.peak_bytes, end_bytes)
        return self.peak_bytes, end_bytes


def profile_row(
    model: torch.nn.Module,
    device: torch.device,
    codes: Dict[int, Dict[str, AffineCode]],
    perms: Dict[int, Dict[str, torch.Tensor]],
    base_hash: str,
    candidates_by_layer: Dict[int, List[AffineEdit]],
    layers: Sequence[int],
    k: int,
    val_batches: Sequence[torch.Tensor],
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    compat_mark = memory_begin(device)
    selected = select_prefix(candidates_by_layer, k, layers)
    states = apply_edit_list(codes, selected)
    apply_ssr_codes(model, codes, perms, states)
    audit = audit_all(codes, states)
    card = cardinality_violations(codes, states)
    changed = changed_coordinates(codes, states)
    compat_mem = memory_end(f"compatibility_selection_K{k}", compat_mark, device)

    mark = memory_begin(device)
    val_nll = evaluate_nll(model, device, val_batches)
    mem = memory_end(f"apg_validation_K{k}", mark, device)
    row = {
        "k_per_layer": int(k),
        "num_layers": len(layers),
        "num_relocations": len(selected),
        "expected_relocations": len(layers) * int(k),
        "changed_coordinates": changed,
        "expected_changed_coordinates": 2 * len(layers) * int(k),
        "selected_layers": sorted(int(x) for x in {e.layer for e in selected}),
        "module_counts": {key: sum(1 for e in selected if e.key == key) for key in ("q", "k")},
        "qgp_score_sum": float(sum(e.score for e in selected)),
        "validation_nll": float(val_nll),
        "validation_ppl": float(math.exp(val_nll)),
        "validation_input_positions": int(sum(batch.shape[-1] for batch in val_batches)),
        "validation_prediction_positions": int(sum(batch.shape[-1] - 1 for batch in val_batches)),
        "compatibility_selection_sec": compat_mem["seconds"],
        "compatibility_starting_allocated_gib": compat_mem["starting_allocated_gib"],
        "compatibility_starting_reserved_gib": compat_mem["starting_reserved_gib"],
        "compatibility_peak_allocated_gib": compat_mem["peak_allocated_gib"],
        "compatibility_peak_reserved_gib": compat_mem["peak_reserved_gib"],
        "compatibility_ending_allocated_gib": compat_mem["ending_allocated_gib"],
        "compatibility_ending_reserved_gib": compat_mem["ending_reserved_gib"],
        "compatibility_incremental_peak_allocated_gib": compat_mem["incremental_peak_allocated_gib"],
        "compatibility_incremental_peak_reserved_gib": compat_mem["incremental_peak_reserved_gib"],
        "validation_forward_sec": mem["seconds"],
        "validation_starting_allocated_gib": mem["starting_allocated_gib"],
        "validation_starting_reserved_gib": mem["starting_reserved_gib"],
        "peak_allocated_gib": mem["peak_allocated_gib"],
        "peak_reserved_gib": mem["peak_reserved_gib"],
        "ending_allocated_gib": mem["ending_allocated_gib"],
        "ending_reserved_gib": mem["ending_reserved_gib"],
        "incremental_peak_allocated_gib": mem["incremental_peak_allocated_gib"],
        "incremental_peak_reserved_gib": mem["incremental_peak_reserved_gib"],
        "audit": audit,
        "cardinality_violations": int(card),
        "finite": bool(math.isfinite(val_nll)),
        "legal": bool(audit["total_illegal_states"] == 0 and card == 0),
        "base_state_hash": base_hash,
    }
    return row, states


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--pt2-root", required=True)
    parser.add_argument("--pt2-data-root", required=True)
    parser.add_argument("--q0-dir", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--allow-p0-quality-fail",
        action="store_true",
        help="Run exploratory profiling when P0 structural gates pass but its reference-PPL gate fails.",
    )
    args = parser.parse_args()
    q0_dir, out = Path(args.q0_dir), Path(args.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    start_wall = time.time()
    partial = out / "P1_PARTIAL.json"
    write_json(partial, {"status": "started", "config": vars(args)})

    q0_path = q0_dir / "FULL_PT2_Q0_AUDIT.json"
    q0 = json.loads(q0_path.read_text(encoding="utf-8"))
    gates = q0["gates"]
    p0_quality_pass = q0.get("status") == "complete" and bool(gates.get("baseline_ppl_within_reference_tolerance"))
    if not gates.get("all_224_modules_have_ternary_state") or not gates.get("full_224_state_reload", {}).get("pass") or gates.get("full_224_state_reload", {}).get("checkpoint_reload_hashes_recorded") != 224:
        raise RuntimeError("P0 Q0 gates did not pass; refusing to run P1")
    if not p0_quality_pass and not args.allow_p0_quality_fail:
        raise RuntimeError("P0 reference-PPL gate failed; pass --allow-p0-quality-fail only for explicitly exploratory profiling")
    if not gates.get("qk_state_parity", {}).get("pass") or not gates.get("qk_detached_reload", {}).get("pass"):
        raise RuntimeError("P0 Q/K parity gates did not pass; refusing to run P1")
    if args.seed != int(q0["config"]["seed"]):
        raise RuntimeError("P1 seed must exactly match the P0 calibration seed")
    if Path(args.pt2_root).resolve() != Path(q0["config"]["pt2_root"]).resolve():
        raise RuntimeError("P1 PT² source root differs from the root used for P0")
    if Path(args.pt2_data_root).resolve() != Path(q0["config"]["pt2_data_root"]).resolve():
        raise RuntimeError("P1 PT² data root differs from the root used for P0")
    if q0["config"].get("pt2_worktree_clean") is not True:
        raise RuntimeError("P0 did not attest to a clean PT² source worktree")
    current_pt2_commit = subprocess.run(
        ["git", "-C", args.pt2_root, "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    current_pt2_status = subprocess.run(
        ["git", "-C", args.pt2_root, "status", "--porcelain", "--untracked-files=all"],
        check=True, capture_output=True, text=True,
    ).stdout
    if current_pt2_status.strip():
        raise RuntimeError("P1 PT² source worktree is not clean")
    if current_pt2_commit != q0["config"]["pt2_commit"]:
        raise RuntimeError(
            f"P1 PT² code commit {current_pt2_commit} differs from P0 {q0['config']['pt2_commit']}"
        )
    p0_source_hashes = {Path(name).name: value for name, value in q0.get("source_hashes", {}).items()}
    shared_source_paths = [
        Path(args.pt2_root) / "quantize.py",
        Path(args.pt2_root) / "pt2_llm" / "quantizer.py",
        Path(args.pt2_root) / "pt2_llm" / "gptq.py",
        Path(args.pt2_root) / "pt2_llm" / "gptq_ssr.py",
        Path(args.pt2_root) / "pt2_llm" / "data.py",
        Path(args.pt2_root) / "pt2_llm" / "eval_ppl.py",
        Path(__file__).resolve().parent / "cegsp_p7_a100_scaling.py",
        Path(__file__).resolve().parent / "cegsp_p9s2_detached_pt2_plugin.py",
    ]
    shared_source_hashes = {}
    for path in shared_source_paths:
        expected_hash = p0_source_hashes.get(path.name)
        actual_hash = sha256_file(path)
        if expected_hash is None or actual_hash != expected_hash:
            raise RuntimeError(f"P1 source hash does not match P0 for {path}")
        shared_source_hashes[str(path.resolve())] = actual_hash
    p0_eval_data = q0.get("data", {}).get("evaluation_data")
    if not p0_eval_data:
        raise RuntimeError("P0 lacks Wikitext-2/C4 evaluation data hashes; refusing unbound P1 evaluation")
    current_eval_data = {
        "wikitext2_test": dataset_tree_manifest(Path(args.pt2_data_root) / "wikitext" / "testdata"),
        "c4_validation": dataset_tree_manifest(Path(args.pt2_data_root) / "c4" / "valdata"),
    }
    for key, manifest in current_eval_data.items():
        if not manifest["files"] or not same_dataset_tree(manifest, p0_eval_data.get(key, {})):
            raise RuntimeError(f"P1 {key} evaluation files differ from or are absent in P0 manifest")
    full_path = q0_dir / "pt2_full_state.pt"
    fp_path = q0_dir / "fp_qk.pt"
    if sha256_file(full_path) != q0["checkpoint"]["sha256"] or sha256_file(fp_path) != q0["checkpoint"]["fp_qk_sha256"]:
        raise RuntimeError("P0 checkpoint/FP reference SHA256 mismatch")
    model_dir = Path(args.model)
    current_config_sha = sha256_file(model_dir / "config.json")
    current_index_sha = sha256_file(model_dir / "model.safetensors.index.json")
    current_index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    current_shard_hashes = {
        name: sha256_file(model_dir / name)
        for name in sorted(set(current_index["weight_map"].values()))
    }
    if current_config_sha != q0["model"]["model_config_sha256"] or current_index_sha != q0["model"]["weight_index_sha256"] or current_shard_hashes != q0["model"]["weight_shard_sha256"]:
        raise RuntimeError("P1 base model files do not match the model used for P0")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    sys.path.insert(0, str(Path(args.pt2_root).resolve()))
    os.environ["PT2_DATA_ROOT"] = args.pt2_data_root
    data_mod = importlib.import_module("pt2_llm.data")
    data_mod.DATA_ROOT = args.pt2_data_root
    pt2_quantize = importlib.import_module("quantize")
    runtime_modules = {
        "pt2_llm.data": data_mod,
        "quantize": pt2_quantize,
        "ternrefine.pt2_hba": importlib.import_module("ternrefine.pt2_hba"),
        "ternrefine.large_model_affine": importlib.import_module("ternrefine.large_model_affine"),
        "ternrefine.pt2_sidecar": importlib.import_module("ternrefine.pt2_sidecar"),
    }
    pt2_root_resolved = Path(args.pt2_root).resolve()
    for name in ("pt2_llm.data", "quantize"):
        module_path = Path(runtime_modules[name].__file__).resolve()
        if not module_path.is_relative_to(pt2_root_resolved):
            raise RuntimeError(f"{name} imported from unexpected path: {module_path}")
    for name in ("ternrefine.pt2_hba", "ternrefine.large_model_affine", "ternrefine.pt2_sidecar"):
        module_path = Path(runtime_modules[name].__file__).resolve()
        if not module_path.is_relative_to(TERNREFINE_SRC.resolve()):
            raise RuntimeError(f"{name} imported from unexpected path: {module_path}")
    runtime_source_hashes = {
        str(Path(module.__file__).resolve()): sha256_file(Path(module.__file__).resolve())
        for module in runtime_modules.values()
    }

    model = pt2_quantize.get_model(args.model, SEQLEN)
    if model is None or str(model.config.model_type).lower() != "llama" or len(get_decoder_layers(model)) != 32:
        raise RuntimeError("P1 loaded model is not the expected Llama-2-7B architecture")
    model.seqlen = SEQLEN
    model.to(device)
    model.config.use_cache = False
    model.eval()

    log("loading the frozen compact PT² Q0; no quant_sequential call")
    codes, perms, qk_checkpoint, module_reload = load_compact_state_and_codes(
        model, full_path, fp_path, q0["coverage"]["modules"]
    )
    parity = state_parity_gate(model, codes, perms, qk_checkpoint)
    if not parity.get("pass"):
        raise RuntimeError("P1 full PT² Q/K state parity gate failed")
    calib_loader, _ = data_mod.get_loaders("wikitext2", nsamples=NSAMPLES, seed=args.seed, seqlen=SEQLEN, model=args.model)
    if len(calib_loader) != NSAMPLES:
        raise RuntimeError(f"expected {NSAMPLES} calibration sequences, got {len(calib_loader)}")
    p1_calibration_hashes = [hashlib.sha256(batch[0].contiguous().numpy().tobytes()).hexdigest() for batch in calib_loader]
    if p1_calibration_hashes != q0["data"]["sample_sha256"]:
        raise RuntimeError("P1 calibration token sequences do not exactly match the P0 PT² calibration samples")
    layers = list(range(32))
    fit_batches = [calib_loader[FIT_INDEX][0]]
    val_batches = [calib_loader[i][0] for i in range(VAL_START, VAL_START + VAL_SAMPLES)]
    fit_hash = sha256_tensor(fit_batches[0])
    val_hash = batches_hash(val_batches)
    val_member_hashes = [sha256_tensor(batch) for batch in val_batches]
    if FIT_INDEX in range(VAL_START, VAL_START + VAL_SAMPLES):
        raise RuntimeError("fit and APG selection indices overlap")
    if fit_hash in val_member_hashes:
        raise RuntimeError("fit sample content overlaps an APG validation sample")

    fit_manifest = {
        "fit_index": FIT_INDEX,
        "fit_sequence_sha256": fit_hash,
        "selection_indices": list(range(VAL_START, VAL_START + VAL_SAMPLES)),
        "selection_sequence_sha256": val_member_hashes,
        "selection_batch_set_sha256": val_hash,
        "fit_index_disjoint_from_selection": FIT_INDEX not in range(VAL_START, VAL_START + VAL_SAMPLES),
        "calibration_samples": NSAMPLES,
        "sequence_length": SEQLEN,
        "fit_input_positions": int(fit_batches[0].shape[-1]),
        "fit_prediction_positions": int(fit_batches[0].shape[-1] - 1),
        "validation_unique_input_positions": int(sum(batch.shape[-1] for batch in val_batches)),
        "validation_unique_prediction_positions": int(sum(batch.shape[-1] - 1 for batch in val_batches)),
        "selection_is_disjoint_from_gradient_fit": True,
        "selection_is_from_p0_ptq_calibration_set": True,
    }
    write_json(out / "P1_DATA_MANIFEST.json", fit_manifest)

    code_hash = state_hash(codes)
    model_requires_grad = bool(getattr(model, "is_gradient_checkpointing", False))
    qgp_chunk = "not_applicable: CPU module-wise scorer; the implementation has no qgp_chunk parameter"

    log("collecting one Q/K quantized-point CE gradient through the complete PT² model")
    gradient_mark = memory_begin(device)
    grads_original = collect_grads(model, fit_batches, layers, device, 1)
    gradient_profile = memory_end("quantized_point_gradient", gradient_mark, device)
    grads = {
        layer: {key: grads_original[layer][key][:, perms[layer][key]] for key in ("q", "k")}
        for layer in layers
    }
    grad_finite = all(bool(torch.isfinite(grads[layer][key]).all().item()) for layer in layers for key in ("q", "k"))
    grad_audit = {
        "backward_count": 1,
        "gradient_tensor_count": sum(len(row) for row in grads.values()),
        "gradient_values_finite": grad_finite,
        "gradient_device_after_collection": "cpu",
        "gradient_dtype_after_collection": sorted({str(x.dtype) for row in grads.values() for x in row.values()}),
        "parameter_gradient_dtype_during_backward": str(target_qk(model, 0)["q"].module.weight.dtype),
        "gradient_checkpointing": model_requires_grad,
        "input_token_positions": fit_manifest["fit_input_positions"],
        "prediction_token_positions": fit_manifest["fit_prediction_positions"],
        "profile": gradient_profile,
    }
    write_json(out / "P1_GRADIENT_AUDIT.json", grad_audit)
    if not grad_finite:
        raise RuntimeError("nonfinite Q/K gradient")

    log("scoring QGP candidates module-wise on CPU")
    qgp_mark = memory_begin(device)
    candidates_by_layer: Dict[int, List[AffineEdit]] = {}
    layer_summary = []
    for layer in layers:
        candidates = build_top_candidates(codes, grads, layer, TOP_K_PER_MODULE)
        if len(candidates) < max(GRID):
            raise RuntimeError(f"layer {layer} has too few legal candidates: {len(candidates)}")
        candidates_by_layer[layer] = candidates
        layer_summary.append({
            "layer": layer,
            "candidate_count": len(candidates),
            "top_score": float(candidates[0].score),
            "top8_score_sum": float(sum(edit.score for edit in candidates[:8])),
        })
    qgp_profile = memory_end("qgp_scoring", qgp_mark, device)
    del grads_original, grads
    gc.collect()

    candidate_mark = memory_begin(device)
    layer_summary.sort(key=lambda row: (-row["top8_score_sum"], row["layer"]))
    candidate_sha = candidate_manifest(out / "FULL_PT2_CANDIDATE_MANIFEST.jsonl", candidates_by_layer, layers)
    candidate_profile = memory_end("candidate_manifest_and_ranking", candidate_mark, device)
    write_json(out / "FULL_PT2_CANDIDATE_SUMMARY.json", {
        "candidate_sha256": candidate_sha,
        "candidate_top_k_per_module": TOP_K_PER_MODULE,
        "total_candidates": sum(len(rows) for rows in candidates_by_layer.values()),
        "qgp_chunk": qgp_chunk,
        "ranking_fixed_once": True,
        "rerank_count": 0,
        "layer_summary": layer_summary,
    })

    log("running first-strict-nonimprovement APG selection")
    baseline_hash = code_hash
    apg_rows: List[Dict[str, Any]] = []
    selected_k = 0
    stop_reason = "reached_grid_end"
    previous_val = float("inf")
    apg_started = time.perf_counter()
    for k in (0, *GRID):
        row, states = profile_row(model, device, codes, perms, baseline_hash, candidates_by_layer, layers, int(k), val_batches)
        apg_rows.append(row)
        write_json(out / "FULL_PT2_APG_CURVE.partial.json", {
            "grid": [0, *list(GRID)],
            "completed_rows": apg_rows,
            "selected_k_so_far": selected_k,
            "stop_reason_so_far": stop_reason,
        })
        if not row["finite"] or not math.isfinite(row["validation_ppl"]):
            raise RuntimeError(f"APG validation at K={k} produced a nonfinite metric; refusing to select a prefix")
        if not row["legal"]:
            raise RuntimeError(f"APG selected state at K={k} is illegal or violates fixed cardinality")
        log(f"APG K={k} val_nll={row['validation_nll']:.8f} relocations={row['num_relocations']}")
        if k == 0:
            previous_val = row["validation_nll"]
            del states
            continue
        if not row["validation_nll"] < previous_val:
            stop_reason = f"first_non_improvement_at_K={k}"
            del states
            break
        selected_k = int(k)
        previous_val = row["validation_nll"]
        del states
    apg_total_sec = time.perf_counter() - apg_started
    selected_edits = select_prefix(candidates_by_layer, selected_k, layers)
    selected_states = apply_edit_list(codes, selected_edits)
    selected_audit = audit_all(codes, selected_states)
    selected_cardinality_violations = cardinality_violations(codes, selected_states)
    selected_changed_coordinates = changed_coordinates(codes, selected_states)
    if selected_audit["total_illegal_states"] != 0 or selected_cardinality_violations != 0:
        raise RuntimeError("selected APG state is not legal or does not preserve cardinality")
    if len(selected_edits) != len(layers) * selected_k or selected_changed_coordinates != 2 * len(layers) * selected_k:
        raise RuntimeError("selected APG patch does not match exact relocation/cardinality contract")
    apply_ssr_codes(model, codes, perms, selected_states)

    expected_hashes = {row["module_id"]: row["checkpoint_reload_weight_sha256"] for row in q0["coverage"]["modules"]}
    qk_names = {f"{layer}.self_attn.{key}_proj" for layer in layers for key in ("q", "k")}
    module_hash_rows = []
    for layer_idx, layer in enumerate(get_decoder_layers(model)):
        for name in ("self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj"):
            module_id = f"{layer_idx}.{name}"
            module = module_by_name(layer, name)
            h = sha256_tensor(module.weight)
            module_hash_rows.append({"module_id": module_id, "hash": h, "is_qk": module_id in qk_names, "matches_q0": h == expected_hashes[module_id]})
    non_qk = [row for row in module_hash_rows if not row["is_qk"]]
    changed_qk = [row for row in module_hash_rows if row["is_qk"] and not row["matches_q0"]]
    if len(non_qk) != 160 or not all(row["matches_q0"] for row in non_qk):
        raise RuntimeError("non-Q/K PT² weights changed during Q/K refinement")

    selected_state_path = out / "FULL_PT2_SELECTED_QK_STATE.pt"
    selected_state_tmp = out / "FULL_PT2_SELECTED_QK_STATE.pt.partial"
    torch.save({
        "format": "CEGSP_TERNREFINE_SELECTED_QK_T_V1",
        "selected_k": selected_k,
        "states": selected_states,
        "state_hash": states_hash(selected_states),
    }, selected_state_tmp)
    os.replace(selected_state_tmp, selected_state_path)
    selected_qk_hashes = {row["module_id"]: row["hash"] for row in module_hash_rows if row["is_qk"]}
    selected_state_hash = states_hash(selected_states)
    selected_patch = {
        "selected_k": selected_k,
        "relocations": len(selected_edits),
        "expected_relocations": 32 * selected_k,
        "changed_coordinates": selected_changed_coordinates,
        "expected_changed_coordinates": 64 * selected_k,
        "selected_layers": sorted({int(edit.layer) for edit in selected_edits}),
        "module_counts": {key: sum(1 for edit in selected_edits if edit.key == key) for key in ("q", "k")},
        "qgp_score_sum": float(sum(edit.score for edit in selected_edits)),
        "base_state_hash": code_hash,
        "selected_state_hash": selected_state_hash,
        "audit": selected_audit,
        "cardinality_violations": selected_cardinality_violations,
        "edit_ids": [[int(edit.layer), str(edit.key), int(edit.row), int(edit.block), int(edit.donor), int(edit.receiver), int(edit.receiver_sign)] for edit in selected_edits],
        "selected_qk_weight_hashes": selected_qk_hashes,
    }
    write_json(out / "FULL_PT2_SELECTED_PATCH.json", selected_patch)

    reload_started = time.perf_counter()
    base_reload_gate = restore_full_state_weights(model, full_path, q0["coverage"]["modules"])
    if not base_reload_gate["pass"]:
        raise RuntimeError("full PT² Q0 reload before selected patch reload failed")
    saved_selected = torch.load(selected_state_path, map_location="cpu", weights_only=True)
    if saved_selected.get("format") != "CEGSP_TERNREFINE_SELECTED_QK_T_V1" or saved_selected.get("state_hash") != selected_state_hash:
        raise RuntimeError("selected Q/K ternary state artifact failed its hash/format gate")
    states_reloaded = saved_selected["states"]
    apply_ssr_codes(model, codes, perms, states_reloaded)
    reloaded_qk_hashes = {
        f"{layer}.{key}": sha256_tensor(target_qk(model, layer)[key].module.weight)
        for layer in layers for key in ("q", "k")
    }
    expected_reloaded_qk_hashes = {
        f"{layer}.{key}": selected_qk_hashes[f"{layer}.self_attn.{key}_proj"]
        for layer in layers for key in ("q", "k")
    }
    selected_reload_gate = {
        "pass": all(reloaded_qk_hashes[key] == expected_reloaded_qk_hashes[key] for key in reloaded_qk_hashes),
        "qk_module_count": len(reloaded_qk_hashes),
        "exact_selected_qk_hash_match_count": sum(reloaded_qk_hashes[key] == expected_reloaded_qk_hashes[key] for key in reloaded_qk_hashes),
        "base_full_state_reload": base_reload_gate,
        "elapsed_sec": time.perf_counter() - reload_started,
    }
    del saved_selected, states_reloaded
    if not selected_reload_gate["pass"]:
        raise RuntimeError("selected full-PT²-plus-Q/K patch reload gate failed")

    log("evaluating the selected patch on untouched official Wikitext-2/C4 windows")
    final_eval_started = time.perf_counter()
    final_metrics = official_metrics(model, args.model, device, args.pt2_data_root, SEQLEN)
    final_eval_sec = time.perf_counter() - final_eval_started
    if not finite_metrics(final_metrics):
        raise RuntimeError(f"selected final metrics are nonfinite: {final_metrics}")
    q0_metrics = q0["baseline"]["metrics"]
    delta_nll = {
        key.replace("_ppl", "_nll"): math.log(float(final_metrics[key])) - math.log(float(q0_metrics[key]))
        for key in final_metrics
    }

    csv_path = out / "FULL_PT2_APG_CURVE.csv"
    csv_fields = [
        "k_per_layer", "validation_nll", "validation_ppl", "num_relocations", "changed_coordinates",
        "compatibility_selection_sec", "compatibility_starting_allocated_gib", "compatibility_peak_allocated_gib",
        "compatibility_peak_reserved_gib", "compatibility_ending_allocated_gib",
        "validation_forward_sec", "validation_starting_allocated_gib", "peak_allocated_gib", "peak_reserved_gib", "ending_allocated_gib",
        "incremental_peak_allocated_gib", "incremental_peak_reserved_gib",
        "validation_input_positions", "validation_prediction_positions", "legal", "cardinality_violations",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in apg_rows:
            writer.writerow({field: row.get(field) for field in csv_fields})

    phases = [gradient_profile, qgp_profile, candidate_profile]
    compat_seconds = sum(row["compatibility_selection_sec"] for row in apg_rows)
    validation_seconds = sum(row["validation_forward_sec"] for row in apg_rows)
    refinement_seconds = gradient_profile["seconds"] + qgp_profile["seconds"] + candidate_profile["seconds"] + compat_seconds + validation_seconds
    apg_peak_alloc = max((row["peak_allocated_gib"] for row in apg_rows), default=0.0)
    apg_peak_reserved = max((row["peak_reserved_gib"] for row in apg_rows), default=0.0)
    apg_start = apg_rows[0]
    apg_end = apg_rows[-1]
    report = {
        "status": "complete" if p0_quality_pass else "exploratory_complete_p0_quality_gate_failed",
        "run_id": out.name,
        "experiment": "Full PT²-LM Llama-2-7B Q0; TernRefine edits only 64 Q/K modules",
        "config": {
            "model": args.model,
            "pt2_commit": q0["config"]["pt2_commit"],
            "verified_current_pt2_commit": current_pt2_commit,
            "pt2_worktree_clean": True,
            "pt2_root": str(Path(args.pt2_root).resolve()),
            "pt2_data_root": str(Path(args.pt2_data_root).resolve()),
            "pt2_q0_sha256": q0["checkpoint"]["sha256"],
            "group_size": GROUP_SIZE,
            "calibration_samples": NSAMPLES,
            "sequence_length": SEQLEN,
            "refinement_scope": "32 layers x Q/K = 64 modules",
            "quantization_scope": "32 layers x Q/K/V/O/Gate/Up/Down = 224 modules",
            "official_pt2": "ATQ+SSR, group=128, nsamples=128, percdamp=0.01, num_p=1",
            "gradient_checkpointing": model_requires_grad,
            "qgp_chunk": qgp_chunk,
            "qgp_device": "CPU, one full Q/K module at a time",
            "dense_compute_dtype": str(next(model.parameters()).dtype),
            "fp32_reference_weights": "CPU fp16 snapshots converted to CPU fp32 fp_padded candidate metadata",
            "gradient_storage": "Q/K parameter gradients backpropagated through the full model; collected gradient copies are CPU float32",
            "apg_grid": [0, *list(GRID)],
            "apg_stopping": "stop at first validation NLL that does not strictly improve",
            "fit_index": FIT_INDEX,
            "validation_indices": list(range(VAL_START, VAL_START + VAL_SAMPLES)),
            "candidate_top_k_per_module": TOP_K_PER_MODULE,
        },
        "integrity": {
            "p0_status": q0.get("status"),
            "p0_reference_ppl_gate_passed": p0_quality_pass,
            "p0_quality_failure_override_used": bool(not p0_quality_pass and args.allow_p0_quality_fail),
            "exploratory_result_not_a_matched_reference_pt2_replication": bool(not p0_quality_pass),
            "p0_gates": q0.get("gates"),
            "p0_p1_shared_source_hashes_match": True,
            "p0_p1_shared_source_hashes": shared_source_hashes,
            "evaluation_data_hashes_match_p0": True,
            "evaluation_data_manifests": current_eval_data,
            "runtime_import_paths_and_sha256": runtime_source_hashes,
            "p1_loaded_module_count": module_reload["module_count"],
            "p1_loaded_exact_hash_match_count": module_reload["exact_deployed_hash_match_count"],
            "p1_qk_module_count": module_reload["qk_module_count"],
            "qk_state_parity": parity,
            "fit_selection_disjoint": fit_manifest["fit_index_disjoint_from_selection"],
            "fit_sample_sha256": fit_hash,
            "selection_batch_set_sha256": val_hash,
            "only_qk_scope_changed": len(non_qk) == 160 and all(row["matches_q0"] for row in non_qk),
            "non_qk_unchanged_module_count": sum(bool(row["matches_q0"]) for row in non_qk),
            "qk_changed_module_count": len(changed_qk),
            "qk_scope_module_count": 64,
            "selected_state_illegal_ternary_count": selected_audit["total_illegal_states"],
            "selected_state_cardinality_violations": selected_cardinality_violations,
            "selected_relocations": len(selected_edits),
            "expected_relocations": 32 * selected_k,
            "selected_changed_coordinates": selected_changed_coordinates,
            "expected_changed_coordinates": 64 * selected_k,
            "selected_state_hash": selected_state_hash,
            "selected_patch_reload_gate": selected_reload_gate,
            "all_apg_rows_legal_and_finite": all(row["legal"] and row["finite"] for row in apg_rows),
        },
        "data": {
            **fit_manifest,
            "fit_selection_overlap": False,
            "apg_selection_is_not_unseen_relative_to_ptq_calibration": True,
            "apg_validation_pass_count": len(apg_rows),
            "cumulative_validation_input_positions": sum(row["validation_input_positions"] for row in apg_rows),
            "cumulative_validation_prediction_positions": sum(row["validation_prediction_positions"] for row in apg_rows),
        },
        "apg": {
            "selected_k": selected_k,
            "stop_reason": stop_reason,
            "curve": apg_rows,
            "candidate_manifest_sha256": candidate_sha,
            "candidate_summary": {"total_candidates": sum(len(rows) for rows in candidates_by_layer.values()), "per_layer": layer_summary},
            "selected_patch_path": str(out / "FULL_PT2_SELECTED_PATCH.json"),
            "selected_qk_state_path": str(selected_state_path),
            "selected_qk_state_sha256": sha256_file(selected_state_path),
        },
        "quality": {
            "q0_baseline_ppl": q0_metrics,
            "q0_reference_ppl": q0["baseline"].get("reference"),
            "q0_reference_ppl_absolute_difference": q0["baseline"].get("absolute_ppl_difference"),
            "q0_reference_ppl_gate_passed": p0_quality_pass,
            "selected_ppl": final_metrics,
            "selected_nll": {key.replace("_ppl", "_nll"): math.log(float(value)) for key, value in final_metrics.items()},
            "delta_nll_selected_vs_q0": delta_nll,
            "heldout_evaluation_sec": final_eval_sec,
        },
        "profiling": {
            "gradient": gradient_profile,
            "qgp_scoring": qgp_profile,
            "candidate_manifest_and_ranking": candidate_profile,
            "compatibility_selection_seconds_total": compat_seconds,
            "compatibility_selection_peak_allocated_gib": max((row["compatibility_peak_allocated_gib"] for row in apg_rows), default=0.0),
            "compatibility_selection_peak_reserved_gib": max((row["compatibility_peak_reserved_gib"] for row in apg_rows), default=0.0),
            "apg_validation_forwards_seconds_total": validation_seconds,
            "apg_validation_peak_allocated_gib": apg_peak_alloc,
            "apg_validation_peak_reserved_gib": apg_peak_reserved,
            "apg_validation_starting_allocated_gib": apg_start["validation_starting_allocated_gib"],
            "apg_validation_ending_allocated_gib": apg_end["ending_allocated_gib"],
            "complete_refinement_seconds": refinement_seconds,
            "complete_refinement_peak_allocated_gib": max(gradient_profile["peak_allocated_gib"], qgp_profile["peak_allocated_gib"], candidate_profile["peak_allocated_gib"], apg_peak_alloc),
            "complete_refinement_peak_reserved_gib": max(gradient_profile["peak_reserved_gib"], qgp_profile["peak_reserved_gib"], candidate_profile["peak_reserved_gib"], apg_peak_reserved),
            "apg_loop_wall_seconds": apg_total_sec,
            "heldout_final_evaluation_excluded_from_refinement_seconds": True,
            "p0_quantization_excluded_from_refinement_seconds": True,
        },
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": importlib.import_module("transformers").__version__,
            "datasets": importlib.import_module("datasets").__version__,
            "pandas": importlib.import_module("pandas").__version__,
            "gpu": torch.cuda.get_device_name(0),
            "total_gpu_memory_gib": torch.cuda.get_device_properties(0).total_memory / (1024 ** 3),
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "model_parameter_dtype": str(next(model.parameters()).dtype),
            "gradient_checkpointing_enabled": model_requires_grad,
        },
        "source_hashes": {
            **runtime_source_hashes,
            str(Path(__file__)): sha256_file(Path(__file__)),
            str(Path(__file__).resolve().parent / "cegsp_p7_a100_scaling.py"): sha256_file(Path(__file__).resolve().parent / "cegsp_p7_a100_scaling.py"),
            str(Path(__file__).resolve().parent / "cegsp_p9s2_detached_pt2_plugin.py"): sha256_file(Path(__file__).resolve().parent / "cegsp_p9s2_detached_pt2_plugin.py"),
            str(Path(__file__).resolve().parent / "../ternrefine_anonymous_code/src/ternrefine/pt2_hba.py"): sha256_file(Path(__file__).resolve().parent / "../ternrefine_anonymous_code/src/ternrefine/pt2_hba.py"),
            str(Path(__file__).resolve().parent / "../ternrefine_anonymous_code/src/ternrefine/pt2_sidecar.py"): sha256_file(Path(__file__).resolve().parent / "../ternrefine_anonymous_code/src/ternrefine/pt2_sidecar.py"),
            str(Path(__file__).resolve().parent / "../ternrefine_anonymous_code/src/ternrefine/large_model_affine.py"): sha256_file(Path(__file__).resolve().parent / "../ternrefine_anonymous_code/src/ternrefine/large_model_affine.py"),
            str(Path(args.pt2_root) / "quantize.py"): sha256_file(Path(args.pt2_root) / "quantize.py"),
            str(Path(args.pt2_root) / "pt2_llm" / "quantizer.py"): sha256_file(Path(args.pt2_root) / "pt2_llm" / "quantizer.py"),
            str(Path(args.pt2_root) / "pt2_llm" / "gptq.py"): sha256_file(Path(args.pt2_root) / "pt2_llm" / "gptq.py"),
            str(Path(args.pt2_root) / "pt2_llm" / "gptq_ssr.py"): sha256_file(Path(args.pt2_root) / "pt2_llm" / "gptq_ssr.py"),
            str(Path(args.pt2_root) / "pt2_llm" / "data.py"): sha256_file(Path(args.pt2_root) / "pt2_llm" / "data.py"),
            str(Path(args.pt2_root) / "pt2_llm" / "eval_ppl.py"): sha256_file(Path(args.pt2_root) / "pt2_llm" / "eval_ppl.py"),
        },
        "timing": {"process_wall_sec": time.time() - start_wall},
        "notes": [
            "Complete PT² Q0 has all 224 decoder projection/MLP linear modules in ternary state; only Q/K are edited.",
            "The forward/backward graph traverses the full PT² Q0 model; V/O/MLP weights are frozen, not restored to FP weights.",
            "Q0 model and refinement compute use dense FP16 fake-quantized weights, not a bit-packed ternary CUDA kernel.",
            "The QGP scorer has no qgp_chunk option: it scores CPU tensors one Q/K module at a time.",
            "APG selection uses indices disjoint from the gradient fit, but those sequences are part of the original 128-sample PT² calibration set; only Wikitext-2/C4 final evaluation is outside that calibration set.",
            "Before profiling, P1 verified the PT² git commit and all shared PT²/helper source hashes against P0, and verified byte-level Wikitext-2/C4 evaluation file manifests against P0.",
            "The TernRefine Python modules were imported from the isolated runtime source tree recorded in runtime_import_paths_and_sha256.",
            "This run is exploratory and must not be presented as a matched-reference PT² replication because the P0 Wikitext-2/C4 PPL gate failed." if not p0_quality_pass else "P0 matched-reference quality gate passed.",
        ],
    }
    write_json(out / "FULL_PT2_REFINEMENT_PROFILE.json", report)
    write_json(out / "FULL_PT2_APG_CURVE.json", {"grid": [0, *list(GRID)], "rows": apg_rows, "selected_k": selected_k, "stop_reason": stop_reason})
    write_json(partial, {"status": report["status"], "result": str(out / "FULL_PT2_REFINEMENT_PROFILE.json"), "elapsed_sec": time.time() - start_wall})
    log(json.dumps({"status": report["status"], "selected_k": selected_k, "refinement_sec": refinement_seconds, "final_ppl": final_metrics, "delta_nll": delta_nll}, ensure_ascii=False))


if __name__ == "__main__":
    main()
