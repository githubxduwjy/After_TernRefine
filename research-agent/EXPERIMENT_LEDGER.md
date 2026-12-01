# TernRefine research ledger

**State as of handoff (2026-11-30):** E18 and Post-E18 review are complete. E19 is not approved. The next planned work is theoretical and representation feasibility analysis, not a model run.

The handoff pack and its `sources/` reports are not included in this repository. Entries below are therefore **handoff-reported summaries**, not independent audits from this checkout. Before quoting or reanalyzing a number, inspect the named source report and, when necessary, the raw cache.

| ID | Question/result summarized by handoff | Baseline / scope | Status in this project | Source named in handoff | Decision |
|---|---|---|---|---|---|
| E02/E05 + Post-E18 | OPT-350M/Affine QGP Addition: four-task Macro 47.217% vs Q0 45.292%, +1.925 pp; paired 95% CI [+1.106,+2.746] | Frozen NLL-selected historical endpoint; repeatedly viewed development tasks | Historical reported evidence | `RESULTS_POST_E18_OPT_EVIDENCE_20261130.md`; `EXPERIMENT_ANALYSIS_RQ1_E05_OPT350M_20261126.md` | Keep as strong tested baseline; not unseen-task or global-optimum evidence |
| E06 / E14-C | Capacity-relaxed variants have setting-specific signals; exact relation to a real cross-group byte constraint remains unresolved | OPT E06 and Llama/PT² E14-C use different settings | Open mechanism question | `MECHANISM_E06_OPT350M_20261126.md`; `RESULTS_E14_C_20261127.md` | Determine exact feasible-set overlap before proposing a method |
| E08 / E11-E12 / E17-D | Single-edit, finite-oracle, and finite-step findings have strict scope limits | Frozen patches/pools, not full ternary-space oracles | Historical mechanism evidence | `RESULTS_E08_20261127.md`; `RESULTS_E11_E12_20261127.md`; `RESULTS_E17D_20261130.md` | Do not infer a universal optimizer bottleneck |
| E16-B / E17-A | Llama/PT² Q0, Removal128, Free128, and Removal-SDC256 differ in budget and protocol scope | 128-edit methods vs 256-edit delivery reference | Historical reported evidence | `RESULTS_E16B_PILOT_20261130.md`; `RESULTS_E17A_20261130.md` | Match actual edit counts for any new method comparison |
| E18 | The tau=.60 downstream branch did not clearly exceed the historical strong endpoint | OPT-350M; 512 PIQA and 512 ARC-Easy examples | Stopped | `E18OPT_MINI_DOWNSTREAM_REPORT_20261130.md` | Do not reopen threshold scanning without a new independent mechanism |
| E19 | Cross-group resource redistribution under actual deployed bytes | No method card, packer/loader proof, or experiment authorization | **NOT APPROVED / NOT RUN** | `TernRefine_Research_Handoff_20261130.md` | First perform zero-GPU feasibility, math, and non-redundancy analysis |

## Recording future work

For any later user-authorized experiment, record the frozen hypothesis, exact deployed-byte accounting, Q0/state hash, actual edit budget, data roles and sample IDs, precision, matched baseline, primary metric, stop rule, exact command, exit code, environment, and report path. Separate evidence from interpretation. Never label a handoff summary, runner script, toy counterexample, or smoke test as model-level empirical evidence.
