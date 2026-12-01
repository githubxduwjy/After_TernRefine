---
name: ternrefine-research
description: Plan falsifiable TernRefine research from E01-E18 source, verify one bounded CPU mechanism hypothesis, and report evidence.
---

# Research iteration skill

1. Read AGENTS.md, research-agent/RESEARCH_PLAN.md, docs/REPRODUCIBILITY.md, protocols/, remote-tools/README.md and relevant implementation/analysis files. Verify actual logs are present before asserting historical results. Treat source code as design evidence, NOT empirical outcome evidence.
2. If the Codex runtime exposes Superpowers skills, actually read/invoke brainstorming for idea generation, writing-plans for pre-registration, systematic-debugging on failure and verification-before-completion before reporting. If unavailable, report that fact; never pretend to call them.
3. Propose 3-5 distinct ideas with mechanism, evidence paths, falsification criteria, baseline, primary metric, confounders, estimated cost and information gain. Rank without making novelty or performance claims unsupported by data.
4. Preregister ONE low-cost test: hypothesis, baseline, intervention, fixed controls, pass/fail/inconclusive thresholds. CPU-only; no paid resources, GPU, downloads, external upload, merges or secrets; total <=20 minutes.
5. First test when no real model data is available: `PYTHONPATH=src python research-agent/scripts/preselection_probe.py`. Also run `PYTHONPATH=src python -m unittest discover -s tests -v` and `PYTHONPATH=src python examples/smoke_test.py`. The preselection probe tests only a constructed score-coverage counterexample, not NLL/accuracy.
6. For actual model experiments demand approved model/data access, freeze baseline/Q0, tokenizer, fit/selection/test split, seeds, identical edit budget and evaluation, patch legality & provenance hashes. If unavailable, do not run or claim actual-model results.
7. Save report as `research-agent/runs/<UTC>/report.md` with exact commands, output, exit codes, commit, actual available skills, toy or real evidence level and a single prioritized next experiment. Make concise `research-agent/runs/LATEST.md` and link artifacts. No fabricated measurements.
