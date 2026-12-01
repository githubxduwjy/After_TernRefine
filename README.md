# TernRefine research code

This repository collects the reusable TernRefine implementation, representative reproduction entry points, selected E01–E18 experiment source, and the CPU-only post-E18 evidence audit.

TernRefine refines an already ternary-quantized model by changing discrete assignments while preserving the codebook and groupwise state cardinality. The reusable implementation is in `src/ternrefine/`.

## Repository map

- `src/ternrefine/`: core ternary state, affine adapters, gradient utilities, and PT2 sidecar support.
- `examples/`, `protocols/`, and `reproduce/`: representative OPT-350M and Llama-2-7B entry points.
- `tests/`: CPU-level core invariants and smoke checks.
- `remote-tools/`: selected source and analysis scripts for RQ1 E01–E18, including the post-E18 offline audit. See `remote-tools/README.md` for scope and environment assumptions.
- `docs/`: reproducibility and external PT2 setup notes.
- `SOURCE_MANIFEST.json`: SHA-256 and size manifest for published files (excluding the manifest itself).

The repository does not contain experiment outputs, model weights, checkpoints, dataset caches, or cluster launch history.

## Quick start

Install the reusable package and run its CPU smoke example:

```bash
python -m pip install -e .
python examples/smoke_test.py
```

For the model-scale examples, install a CUDA build of PyTorch appropriate for the host and then the pinned dependencies:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1
python -m pip install -r requirements.txt
python -m pip install -e .
```

Model and data assets must be supplied externally. Formal evaluation runners stop if required real data are unavailable; they do not silently substitute synthetic text.

## Reproduction entry points

| Purpose | Command |
| --- | --- |
| CPU-only core smoke example | `python examples/smoke_test.py` |
| OPT-350M evaluation-point control | `bash reproduce/eval_point_opt350m.sh --help` |
| Llama-2-7B evaluation-point control | `bash reproduce/eval_point_llama2.sh --help` |
| Llama-2-7B PT2 + TernRefine example | `bash reproduce/llama2_pt2.sh --help` |
| Patch/result metadata audit | `python scripts/audit_patch.py --result path/to/result.json` |

The experiment-specific scripts under `remote-tools/` preserve the source used in the historical RQ1 runs. They are not all standalone commands: some use the original project result layout and import companion scripts from the same directory. Their dependencies and data requirements are described in `remote-tools/README.md`.

## Evaluation discipline

- Keep fitting, selection, language-model test, and downstream evaluation data roles explicit.
- Do not use Wikitext-2/C4 test data or downstream tasks to select an edit.
- Record model revision, tokenizer, seed, split/sample IDs, GPU/software versions, state hashes, and patch legality audits with each run.
- Treat the post-E18 CPU audit as analysis of its specified historical evidence, not as a full candidate-pool Oracle or a new experiment.
- A logical ternary artifact or dense fake-quant profile is not proof of production bit-packed deployment parity.

See `docs/REPRODUCIBILITY.md` and `remote-tools/README.md` for details.

## TernRefine research workflow

The repository includes a TernRefine-specific research workflow at `.agents/skills/ternrefine-research/SKILL.md`, with its operating rules in `AGENTS.md` and project plan, goal, budget, ledger, and report template under `research-agent/`. Read `research-agent/RESEARCH_PLAN.md` before using it.

## Follow-on research direction

The intended follow-on asks whether TernRefine's **per-group side-state-count conservation** is stricter than the **real deployment-byte constraint**, and, if so, whether cross-group redistribution of ternary states can improve genuinely unseen downstream tasks while staying within that actual budget. This is a research question, not an established method. The first step is zero-GPU mathematical, encoding, and novelty analysis against Addition, Removal, Free Occupancy, E06, and E14-C—not another candidate-ranking or preselection variant.

The handoff reports OPT-350M QGP Addition as the current tested development baseline and records that E19 has not been approved. Historical benchmark tasks are already development-exposed. The repository contains selected experiment source but not the handoff's result reports, raw caches, model/data assets, or production packer/loader/kernel; source code alone is not evidence of those results or of byte parity.

Default limits in `research-agent/config.yaml` are CPU-only, at most 20 minutes, no new spend, no network, and no data upload. E19 and model/GPU experiments remain unapproved; the configuration does not grant authorization. This repository update does not launch an experiment or create an Automation.

Generated `research-agent/runs/` outputs are gitignored so raw logs and results are not published by default; review any artifact before explicitly sharing it.
