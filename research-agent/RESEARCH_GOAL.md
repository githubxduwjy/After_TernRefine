# TernRefine follow-on research goal

This is a project-specific goal, adapted from the 2026-11-30 research handoff. It is a research direction, not an approved algorithm or experiment.

## Research question

Is TernRefine's per-group side-state-count conservation stricter than the actual deployed byte constraint? If so, can legally redistributing ternary state resources across groups improve downstream accuracy on a genuinely unseen task family while keeping the exact serialized deployment cost no higher than the original model?

## Scientific contribution sought

Identify a real feasible-set gap between CPSR's groupwise conservation and the production encoder's byte budget, then derive a new, falsifiable allocation mechanism that uses information beyond existing QGP Addition/Removal/Free scoring. The method must account for the actual packer, sidecar/SSR metadata, loader, and inference representation. If the feasible set is already covered by Addition, Removal, Free Occupancy, E06, or E14-C, or if it cannot preserve actual deployed bytes, stop this hypothesis rather than renaming it.

QGP, CPSR, APG, more Top-K candidates, a new threshold, or a generic ranking/curvature tweak are not by themselves new contributions.

## Current evidence and baselines

- **OPT-350M/Affine:** the user-supplied handoff reports Q0 45.292% and frozen NLL-selected QGP Addition 47.217% four-task Macro, +1.925 pp (paired 95% CI [+1.106,+2.746]). These are development-exposed tasks, and the underlying result files are not included in this repository. Verify original reports before independent claims.
- **Llama-2-7B/PT²:** the handoff reports Q0 51.831%, QK-Removal128 53.084%, QK-Free128 53.194%, and Removal-SDC256 53.544%. Different edit counts must not be compared as matched-budget algorithm wins.
- Existing QGP Addition is a strong baseline, not the sought contribution. NLL is a mechanism/calibration proxy, not the final objective.

See `research-agent/RESEARCH_PLAN.md` for protocols, evidence boundaries, source provenance, and no-go gates.

## Data and evaluation constraints

- Prioritize OPT-350M for any future model-level falsification. Do not use 7B/8B for algorithm trial and error.
- Existing QA task results were repeatedly used in development; do not describe those tasks as unseen. A generalization claim requires a separate task family/domain frozen before method selection.
- Match Q0, codebook, precision, candidate/data conditions, and actual edit budget. Keep historical NLL-selected Addition as a separate delivery reference from the matched-budget Addition control.
- No result cache, model weights, dataset, or production packer/loader/kernel is included in this repository. Do not infer empirical outcomes or byte parity from source code alone.

## Current stage and stop rules

- **Current stage:** zero-GPU feasibility, mathematical definition, and non-redundancy analysis of the real deployment constraint.
- **E19:** not approved. There is no current authorization for GPU or model evaluation.
- **Default budget:** CPU-only, at most 20 minutes for a bounded review, zero new spend, no network, no external data upload. A config file does not grant authorization.
- **No-go:** per-group counts are a production-format requirement; candidate transfers are illegal; exact byte/metadata cost exceeds the original; the feasible set is equivalent to a tested method; or no additional predictive information/mechanism can be derived.
- **Next gate:** a mechanism card with an independent falsifiable prediction and exact cost accounting. Only an explicit later user request can authorize a model experiment.
