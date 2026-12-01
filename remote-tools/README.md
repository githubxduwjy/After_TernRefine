# RQ1 source archive

This directory contains selected Python source and analysis helpers for the completed RQ1 E01–E18 research sequence. No result JSON, prediction cache, model asset, or remote launch shell script is included.

These files are a historical code archive, not a declaration of the active research hypothesis. The current follow-on question and its no-go gates are in `research-agent/RESEARCH_PLAN.md`; do not infer empirical results from runner or analysis source alone.

## Scope and use

- Files named `cegsp_rq1_*` are experiment runners or shared experiment helpers; `analyze_rq1_*` files analyze saved experiment outputs.
- `analyze_post_e18_opt_evidence.py` and `post_e18_patch_reader.py` perform the retrospective CPU-only OPT audit.
- Companion imports are kept together in this directory so Python can resolve the historical module names. The pinned Python dependencies are in `requirements-rq1-cu124.txt`; install a matching CUDA PyTorch wheel separately.
- Several experiment runners preserve the original `/root/CEGSP/results` layout and frozen artifact hashes. They need the matching private/external data and checkpoints; the repository does not include those assets.
- These scripts are research snapshots, not a stable public API. Inspect each script's CLI and path constants before using it in a new environment.
- No password, SSH credential, model checkpoint, dataset cache, or experiment result is intended to be part of this code archive.

## CPU-only post-E18 audit

From the repository root, after placing the matching historical RQ1 artifacts under the ignored `results/remote-runs/` tree:

```bash
python remote-tools/analyze_post_e18_opt_evidence.py
```

The script validates hashes and protocols before writing its audit outputs. Missing or mismatched inputs should be treated as a failed audit, not repaired by swapping in different results.

## Files

- `requirements-rq1-cu124.txt`
- `analyze_post_e18_opt_evidence.py`
- `analyze_rq1_e02_downstream.py`
- `analyze_rq1_e03_mechanism_opt350m.py`
- `analyze_rq1_e04_opt350m.py`
- `analyze_rq1_e05_budget_curves_opt350m.py`
- `analyze_rq1_e06_energy_opt350m.py`
- `analyze_rq1_e07_interactions.py`
- `analyze_rq1_e08_finite_step.py`
- `analyze_rq1_e09_projection.py`
- `analyze_rq1_e10_sdc.py`
- `analyze_rq1_e14_budget_equivalence.py`
- `analyze_rq1_e14_gradient_audit.py`
- `analyze_rq1_e14_spaces.py`
- `analyze_rq1_e14_warm_budgets.py`
- `analyze_rq1_e15_incumbent.py`
- `analyze_rq1_e16b_pilot.py`
- `analyze_rq1_e17a.py`
- `analyze_rq1_qdr_opt350m.py`
- `audit_rq1_e16a.py`
- `benchmark_rq1_e05_batchsize_opt350m.py`
- `cegsp_e1_cross_model_apg.py`
- `cegsp_full_pt2_llama7b_p1_profile_a100.py`
- `cegsp_p7_a100_scaling.py`
- `cegsp_q2_equal_budget_opt350m_a100.py`
- `cegsp_rq1_e01_heldout_opt350m.py`
- `cegsp_rq1_e01_occupancy_opt350m.py`
- `cegsp_rq1_e02_downstream_opt350m.py`
- `cegsp_rq1_e04_evaluate_opt350m.py`
- `cegsp_rq1_e04_gradient_select_opt350m.py`
- `cegsp_rq1_e05_budget_curves_opt350m.py`
- `cegsp_rq1_e06_energy_opt350m.py`
- `cegsp_rq1_e06_extend_opt350m.py`
- `cegsp_rq1_e07_interactions_opt350m.py`
- `cegsp_rq1_e08_composition_llama.py`
- `cegsp_rq1_e08_finite_step_llama.py`
- `cegsp_rq1_e09_projection_llama.py`
- `cegsp_rq1_e10_sdc.py`
- `cegsp_rq1_e11_global_oracle_llama.py`
- `cegsp_rq1_e14_gradient_audit.py`
- `cegsp_rq1_e14_space_reference.py`
- `cegsp_rq1_e15_incumbent.py`
- `cegsp_rq1_e16_objective.py`
- `cegsp_rq1_e16_stage1.py`
- `cegsp_rq1_e16b_pilot.py`
- `cegsp_rq1_e17a.py`
- `cegsp_rq1_e17a_resume.py`
- `cegsp_rq1_e17d.py`
- `cegsp_rq1_e17d_followup.py`
- `cegsp_rq1_e18_mini_downstream_opt350m.py`
- `cegsp_rq1_e18_opt_stage1.py`
- `cegsp_rq1_llama_pt2_replication.py`
- `cegsp_rq1_qdr_opt350m.py`
- `post_e18_patch_reader.py`
- `prepare_rq1_e16b_pilot.py`
- `cegsp_p9s2_detached_pt2_plugin.py`
