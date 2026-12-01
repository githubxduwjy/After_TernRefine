# Research plan: After_TernRefine (provisional)

## Repository-evidenced context
- TernRefine changes ternary states while retaining fixed codebooks and groupwise side-state cardinality. QGP scores legal moves and APG chooses prefixes. See README.md and src/ternrefine/core.py.
- OPT-350M protocol uses Q/K layers, group size 128 and a layer-balanced fixed budget. See protocols/eval_point_opt350m.yaml.
- Large-model ranking retains only the best first-order legal relocation from each group before global/layer ranking. See docs/REPRODUCIBILITY.md.
- E01–E18 experiments are retained as source scripts in remote-tools/, not raw result JSON, model checkpoints, caches or cluster launches. See CODE_SCOPE.md and remote-tools/README.md.

## Candidate ideas, not established findings

| Priority | Hypothesis | Fair minimum test | Real metric / constraints |
|---|---|---|---|
| P0 | One-best-per-group preselection misses disjoint high-scoring same-group edits | CPU toy candidate coverage under identical K; compare capped vs uncapped legal pool | Later same-Q0 same-budget held-out NLL on real model |
| P1 | APG first non-improvement might be sensitive to selection noise | CPU curve behavior then real repeated selection study | Independent selection NLL, forward cost |
| P2 | First-order QGP ranking may overestimate interacting moves | CPU finite-step counterexample then model-matched study | Held-out NLL vs linearized score |
| P3 | Layer-balanced allocation may miss budget-efficient options | Mechanism check, then freeze equal total edits and model | W2/C4 NLL and latency |
| P4 | Legal sidecar state may not imply deployed PT2 parity | Mock round-trip then actual sidecar export/reload | Exact symbolic parity; numerical tolerance |

## Preregistered first CPU test (MECHANISM_ONLY)
Construct Group A state [1,1,0,0], gradient [10,8,0,0], and Group B state [1,0], gradient [1,0]. Use all +1 registered receiver signs, mu=0 and alpha=1. K=2 relocations.
Primary metric: `toy_preselection_score_gap` = full legal candidate-pool QGP-score sum minus one-best-per-group QGP-score sum.
One-per-group should score 11, full compatible pool 18 and difference 7. Check fixed group side-state count and disjoint coordinates. This is a constructed logical illustration, NOT observed language-model improvement.

## Real experiment gate
Before a larger experiment, obtain real historical results, approved model/data/compute, frozen Q0/checkpoint hash, seeds and split IDs, baseline and exact metrics. Confirm the user's scientific target and acceptable compute budget. Do not download models or invoke GPU without approval.

## Cloud Codex prompt
In this repository invoke `$ternrefine-research`, inspect actual code and experimental protocols, propose 3–5 falsifiable ideas, and run the preregistered CPU-only first test and existing core tests in Codex Cloud. Record actual command logs and exit codes. Output evidence-limited findings and ONE recommended next real-model test, then submit high-signal summary for review. Do not claim cloud execution until the cloud run exists.
