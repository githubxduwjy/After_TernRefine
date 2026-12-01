# TernRefine follow-on research plan

**Status:** Direction corrected from the generic code-optimization framing. This is a scientific question and a gated plan, not a new algorithm or experiment authorization. As of the 2026-11-30 handoff, E19 is not approved and no new GPU run is authorized.

## 1. The research question

TernRefine's CPSR requires the number of ternary side states in each quantization group to remain fixed. The follow-on question is:

> Is per-group side-state-count conservation stricter than the true deployed representation constraint, and, if it is, can cross-group redistribution of ternary state resources improve genuinely unseen downstream-task capability while preserving the actual deployed byte budget?

This continues the original TernRefine structural constraint. It does not treat QGP, CPSR, APG, or a new name for a ranking heuristic as a contribution. Language-model NLL may help diagnose a mechanism; it is not the final objective.

The formal target is only a placeholder until the real codec is inspected:

\[
\min_{T\in\Omega_{\rm legal}} L_{\rm task}(Q(T))
\quad\text{subject to}\quad
\operatorname{Bytes}_{\rm deploy}(T)\leq
\operatorname{Bytes}_{\rm deploy}(T_0).
\]

`Bytes_deploy` must be computed from the actual serializer/packer, sidecar or SSR metadata, loader, and inference representation. Neither \(\sum_g k_g\) nor an unchanged tensor shape is a valid substitute for an audited byte count. Whether PT²/SSR permits cross-group transfers is currently **unknown**.

## 2. Evidence and limits

The following numbers are **reported in the user-supplied handoff pack**. The underlying source reports and raw result caches are not included in this repository; retrieve and inspect them before making an independent empirical claim.

| Evidence summarized in handoff | Reported result | What it supports | What it does not support |
|---|---|---|---|
| OPT-350M/Affine historical four-task development evaluation | Q0 45.292%; frozen NLL-selected QGP Addition 47.217%; +1.925 pp, paired 95% CI [+1.106,+2.746] | A strong, specific comparison baseline on repeatedly exposed tasks | Unseen-task generalization, a global optimum, or a cross-group byte-budget method |
| E06 and E14-C capacity variants | Free/capacity-relaxed variants have useful but setting-specific signals | Capacity allocation deserves a precise comparison to the real representation | That cross-group redistribution is new, legal, byte-neutral, or better than Addition |
| E05 and Post-E18 OPT audit | The measured historical rules did not establish a reproducible improvement over Addition; the full discrete space was not enumerated | There is no current evidence-backed E19 optimizer | That no better legal state exists anywhere |
| E16-B/E17-A/E17-D Llama-2/PT² results | Removal/Free results depend on budget and evaluation scope; some module-wide runs had numerical failures | Preserve matched-budget and native-FP16 boundaries | A direct OPT-vs-Llama causal explanation |
| E18 and Post-E18 decision | The \(\tau=.60\) branch did not establish a downstream advantage and was stopped | Keep that branch closed | A universal occupancy-to-direction law |

The source filenames are listed in the handoff pack's `sources/` directory. They are not repository-relative paths. Do not treat this summary table as a substitute for those source reports when exact claims or reanalysis are needed.

## 3. First task: establish whether the proposed freedom exists

The first deliverable is a **zero-GPU feasibility and novelty analysis**, not an experiment. Answer these questions with source-level evidence:

1. **Actual representation:** Which fields determine packed bytes in the target ternary format? Inspect the real packer, loader, sidecar/SSR encoding, and kernel contract. If these are not available, mark the constraint `UNKNOWN`; do not claim fixed bytes.
2. **Exact legal set:** Define which state transfers are accepted by that deployed path and compute the resulting bytes, metadata, and any indexing/latency cost. Do not assume that preserving total \(\sum_g k_g\) preserves bytes.
3. **Non-redundancy:** Compare the resulting feasible set precisely with QGP Addition/Removal, Free Occupancy, E06 layer-level conservation, and E14-C fixed-symbol/free-capacity variants. If it is equivalent to an existing method, stop or state the exact remaining distinction.
4. **New optimization information:** Explain what information a new allocator uses beyond QGP's legal-move score, why it should predict task-relevant marginal value across groups, and what observation would falsify that prediction. Terms such as “shadow price” or “global budget” are not contributions without a derivation.
5. **Scientific positioning:** Check relevant literature only after the mechanism is defined. Distinguish a new constrained problem or mechanism from generic coordinate search, budget tuning, and a deployment engineering exercise.

### No-go conditions

Stop the cross-group hypothesis without GPU work if the production format fixes each group's state count; if the proposed transfers are not legal in the actual encoder; if exact byte/metadata cost exceeds the budget; if the feasible set reduces to an already tested Addition/Removal/Free method; or if no new predictive mechanism can be stated. An inconclusive artifact inventory is not evidence that the method is impossible, but it is also not permission to claim deployability.

## 4. Conditional mechanism card

Only if the feasibility and non-redundancy checks pass, write a one-page card before considering a model run. It must contain:

- one falsifiable mechanism and its mathematical definition;
- strongest supporting and opposing evidence, with source paths;
- why it can beat the matched-budget QGP Addition baseline, not merely Q0;
- actual deployed bytes and metadata accounting;
- the extra information used and why it is affordable;
- a held-out prediction and explicit no-go criterion;
- the smallest OPT-350M comparison, data roles, precision, state hashes, and cost.

If the card cannot explain a plausible advantage over the tested strong baseline, do not create E19.

## 5. Conditional experiment sequence

No experiment is currently approved. If the user later explicitly requests testing and the mechanism card passes:

1. Start with OPT-350M; do not use 7B/8B as an algorithm sandbox.
2. Freeze the same Q0, codebook, precision, candidate/data conditions, and actual number of edits. Compare against same-edit-count QGP Addition. Report historical NLL-selected Addition separately as a delivery reference.
3. Reuse prior scores only after verifying state hashes, task protocol, and sample IDs. Do not repeat complete historical baselines merely to fill a table.
4. Historical QA tasks are development-exposed. A claim about unseen task families requires a new family/domain frozen before method selection; changing calibration windows or model initialization is not a substitute.
5. Verify the packed artifact through the actual target packer/loader/kernel before making a fixed-byte or production-deployment claim.
6. Consider Llama/PT² only after an OPT gate passes and there is explicit authorization. Any cross-model comparison must match actual edit budget and keep the 256-edit delivery reference separate.

The default `research-agent/config.yaml` permits no GPU, network, new spend, or external data upload. A future user request to experiment must resolve these limits explicitly; this file does not grant authorization.

## 6. Not the current research direction

The following may be implementation details or separate future questions, but they are not substitutes for the main question above: one-best-per-group candidate preselection, Top-K expansion, APG stopping-noise sweeps, generic curvature/finite-difference ranking, more gradients, or a new threshold scan. A constructed CPU toy case can establish only the behavior encoded in that toy; it cannot establish model NLL, downstream accuracy, byte parity, or scientific value.

## 7. Handoff and source provenance

This plan is based on `TernRefine_NewProject_Handoff_Pack_20261130.zip` supplied on 2026-12-01, especially `TernRefine_Research_Handoff_20261130.md` and its cited `sources/` reports. The source bundle and original paper PDF have not been added to this public code repository. E01–E18 runner code under `remote-tools/` is not empirical evidence by itself. If the handoff's summary conflicts with an original report or raw artifact, report the conflict and resolve it before stating a result.
