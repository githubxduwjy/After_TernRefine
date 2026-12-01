# Reproducibility Notes

This repository provides the reusable core implementation, representative entry points, and a separate archive of selected historical RQ1 source scripts:

| Component | Command |
| --- | --- |
| CPU smoke/invariant example | `python examples/smoke_test.py` |
| OPT-350M evaluation-point mechanism control | `bash reproduce/eval_point_opt350m.sh --help` |
| Llama-2-7B Q-point vs FP-point control | `bash reproduce/eval_point_llama2.sh --help` |
| Llama-2-7B PT2 + TernRefine example | `bash reproduce/llama2_pt2.sh --help` |

The `remote-tools/` directory includes the RQ1 E01–E18 source and selected analysis dependencies. Unrelated historical debugging scripts, cluster launch files, raw logs, checkpoints, and caches are excluded.

The YAML files in `protocols/` are protocol documentation rather than automatic configuration inputs. The executable settings are passed through each runner's command-line interface and should be recorded in the run manifest.

The OPT control defaults to the paper's layer-balanced budget of 16 relocations per layer (384 relocations and 768 changed coordinates). The legacy global-greedy allocation can be selected explicitly with `--allocation global_greedy`; the result manifest records which allocation was used. The Llama control is a distinct three-split ordinary-affine replication: fit indices `0/17/33`, offsets `0/34816/67584`, all 32 decoder layers and 64 Q/K modules, a shared legal Q/FP pool, layer-balanced `K=16` per layer, 512 relocations, and 1024 changed coordinates. Neither control uses downstream data for selection, refitting, QAT, or reranking.

## Data Boundaries

TernRefine uses separate roles for fitting, APG selection, and final evaluation:

- fitting data computes the single quantized-point task gradient;
- APG selection data chooses the prefix length, including the possibility of returning `K=0` / the original `Q0`;
- WikiText2/C4 test and downstream tasks are evaluated only after patch selection;
- downstream tasks are never used for patch selection.

## External Assets

The following assets must be supplied by the user or cluster environment:

- pretrained OPT-350M or Llama-2-7B model directories, or equivalent Hugging Face identifiers when downloads are permitted;
- calibration/evaluation data caches;
- a compatible external PT2 checkout for strong-initializer examples;
- CUDA GPU resources for model-scale examples.

The repository `.gitignore` excludes model weights, checkpoints, caches, raw results, and credentials.

Formal evidence runners disable synthetic data fallback. If WikiText-2 or C4 is unavailable from the real dataset or an explicit cache, the runner stops instead of emitting a result with deterministic placeholder text.

## Provenance and receiver convention

Language-model robustness controls and downstream evaluation endpoints are independent result families. A downstream endpoint is never used to select a patch, and a loss improvement is not presented as a downstream improvement without a separate evaluator run. For ordinary-affine codes, the receiver sign is determined from the pre-quantization residual `W_FP - mu_g`; for an external PT2 initializer, receiver signs must come from the exported sidecar/SSR metadata rather than an inferred FP residual.

## Expected Scope of Claims

This artifact supports inspection of the algorithm, the key quantized-point-vs-FP-point mechanism example, and one clean large-model PT2 deployment example. It should not be described as containing every appendix ablation or every model-family runner.

## Large-Model Candidate Preselection

The large-model implementation uses an explicit efficiency preselection: for each quantization group, it retains the best first-order legal relocation before forming the global/layerwise ranking. This is narrower than enumerating every coordinate-disjoint relocation inside the same group. The selected patch itself is still audited for coordinate-disjointness, finite weights, legal ternary states, and exact groupwise side-state cardinality.

APG curves include a `K=0` validation row. The first nonzero prefix is accepted only if it strictly improves over this baseline row.

The implementation module retains the internal filename `pt2_hba.py` for compatibility with the compact source layout; all reviewer-facing protocol fields, logs, result files, and curve names use the paper's APG terminology.
