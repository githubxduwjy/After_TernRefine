# TernRefine research operating rules

For research planning or experiment design, use the project skill at
`.agents/skills/ternrefine-research/SKILL.md`. Start with
`research-agent/RESEARCH_PLAN.md` and `research-agent/RESEARCH_GOAL.md`.

The current scientific direction is the possible gap between TernRefine's
per-group side-state-count conservation and the actual deployed byte budget.
Do not replace it with generic candidate preselection, more Top-K search,
another gradient schedule, or a toy probe unless the user changes the goal.
First establish the real encoder/packer/loader/kernel contract and compare the
legal feasible set with Addition, Removal, Free Occupancy, E06, and E14-C.

This checkout is primarily a code archive. The historical handoff summaries,
raw result caches, model weights, datasets, and production deployment path are
not all present here. Treat runner code as implementation evidence, not as
proof that an experiment ran. Label handoff-reported numbers and verify their
named source reports before independent claims. Historical QA benchmarks are
development-exposed, not unseen-task confirmation.

The first planned work is mathematical, representation, and novelty analysis
with zero GPU. The project state says E19 is not approved. These files and
their default budgets do not authorize an experiment. Only act on a current
explicit user request, and stay within the configured budget; do not download
models, upload data, create paid resources, or run GPU work without explicit
authorization. Do not create recurring Automations, merge PRs, publish results,
or send external messages unless requested.

If an experiment is later authorized, freeze the hypothesis, Q0/codebook,
actual edit and byte budgets, precision, data roles/sample IDs, baselines,
primary metric, and no-go rule before running. Start at OPT-350M. Keep
same-edit-count QGP Addition distinct from the historical NLL-selected
delivery endpoint. Preserve native precision and source provenance.

Report observations, handoff summaries, inference, and proposals separately.
Never claim unseen-task generalization from repeatedly viewed tasks, global
optimality from a finite pool, or fixed deployment bytes without the actual
serializer/loader/kernel evidence.
