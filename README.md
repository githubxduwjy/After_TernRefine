# TernRefine research code

This repository collects the reusable TernRefine implementation, representative reproduction entry points, selected E01–E18 experiment source, and the CPU-only post-E18 evidence audit.

TernRefine refines an already ternary-quantized model by changing discrete assignments while preserving the codebook and groupwise state cardinality. The reusable implementation is in `src/ternrefine/`.

## Repository map

- `src/ternrefine/`: core ternary state, affine adapters, gradient utilities, and PT2 sidecar support.
- `examples/`, `protocols/`, and `reproduce/`: representative OPT-350M and Llama-2-7B entry points.
- `tests/`: CPU-level core invariants, smoke checks, and research-skill routing checks.
- `remote-tools/`: selected source and analysis scripts for RQ1 E01–E18, including the post-E18 offline audit. See `remote-tools/README.md` for scope and environment assumptions.
- `docs/`: reproducibility and external PT2 setup notes.
- `.agents/skills/research-methodology/`: reusable scientific workflow for questions, methods, experiments, blockers and reporting.
- `research-agent/ACTIVE_QUESTION.md`: provisional current scientific question, separate from the reusable skill.
- `SOURCE_MANIFEST.json`: frozen SHA-256 snapshot of the earlier published archive; it is not an automatically refreshed manifest for subsequent commits.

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

## Research workflow: methodology versus question

Use the generic repository skill `.agents/skills/research-methodology/SKILL.md` for scientific method, experimental protocols, evidence, and status reporting. `AGENTS.md` defines source priority and permission boundaries. The **current** question lives in `research-agent/ACTIVE_QUESTION.md` and can be superseded by a more specific user request.

The historical `research-agent/RESEARCH_GOAL.md` and `research-agent/RESEARCH_PLAN.md` preserve the earlier cross-group, exact-deployment-byte hypothesis and its E19 approval boundary. They are **historical research context**, not a mandatory first step for unrelated current studies. Historical QA benchmarks are development-exposed, not unseen confirmation. The public repository does not include separately delivered V3 research packages or original model/result caches unless those are committed explicitly.

Default `research-agent/config.yaml` limits remain CPU-only, 20 minutes, zero new spend, no network, and no external uploads. A configuration limit is not run authorization; only a current explicit request and permitted environment can authorize an experiment.

Generated `research-agent/runs/` outputs are gitignored so raw logs and results are not published by default; review any artifact before explicitly sharing it.
