# Manuscript-to-code map

| Manuscript item | Workflow or reference |
|---|---|
| Table 1: main city-size comparison | `scripts/run_main_evaluation.sh`, then `scripts/run_tables.sh table1` (baselines referenced in `baseline/README.md`) |
| Table 2: leave-one-region-out comparison | `scripts/run_leave_one_region_out.sh`, then `scripts/run_tables.sh table2` (baselines referenced in `baseline/README.md`) |
| Table 3: module- and component-level ablation | `scripts/run_module_ablations.sh`, `scripts/run_component_ablations.sh`, then `scripts/run_tables.sh table3` |
| Explanation distillation | `scripts/run_explanation_distillation.sh` |
| Case-study predictions and LIME | `scripts/run_case_study_outputs.sh` |
| Bootstrap metric uncertainty | `scripts/run_city_bootstrap.sh` |
| Independent prediction intervals | `scripts/run_independent_calibration.sh` |
| Computational efficiency measurements | `scripts/run_efficiency_measurement.sh` |
| PPO reward sensitivity | `scripts/run_ppo_penalty_sensitivity.sh` |
| LoRA similarity threshold | `scripts/run_lora_similarity_threshold.sh` |
| Figs. 2(a–h), 3(a–e), 4(a–c), 5(a,c), 6(b–d), and Supplementary Figs. 1(a,b), 2(a–e) | `scripts/run_figures.sh` (`data/figures/`; base maps in `resources/RESOURCES.md`) |

The literature-frequency values in Fig. 2(h) (`data/figures/Fig2/Fig2h_factor_studies.csv`)
were collected manually through factor-specific Web of Science searches.
