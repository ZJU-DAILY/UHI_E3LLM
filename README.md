# UHI-E3LLM

UHI-E3LLM is an end-to-end large language model (LLM)-based framework for forecasting monthly Urban Heat Island (UHI) intensity and generating factor-level explanations. The codebase provides the experimental workflows described in our paper, including data preprocessing, supervised fine-tuning (SFT), LoRA adapter fusion, PPO-based alignment, explainability enhancement, inference, leave-one-region-out evaluation, ablation studies, uncertainty quantification, sensitivity analyses, and figure reproduction. Official repositories for the comparative baselines are listed in [baseline/README.md](baseline/README.md).

The experiments use
[DeepSeek-R1-Distill-Llama-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B).
[DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
can be used for the resource-limited demo.

## Repository structure

```text
UHI_E3LLM/
|-- baseline/                   # Official baseline repository references
|-- data/                       # Datasets for figure reproduction
|-- docs/                       # Inputs, splits, and manuscript-to-code map
|-- environment/                # Environment for all workflows
|-- resources/                  # External base-map guide (RESOURCES.md) and QGIS layout calibration
|-- scripts/                    # Executable manuscript workflows and figure plotting scripts
|-- src/                        # UHI-E3LLM training, inference, reward, and parsing
|-- LICENSE
|-- README.md
`-- requirements.txt
```

Detailed documentation:

- [Baseline references](baseline/README.md)
- [Dataset lineage and splits](docs/DATASET_AND_SPLITS.md)
- [Final model inputs](docs/INPUT_FEATURES.md)
- [Manuscript-to-code map](docs/MANUSCRIPT_MAP.md)
- [External base-map resources](resources/RESOURCES.md)

## Environment

The experiments were conducted using the environment listed below.

| Component | Experimental environment |
|---|---|
| Operating system | Ubuntu 20.04.6 LTS, Linux kernel 5.15.0 |
| CPU | Intel Xeon Platinum 8368 @ 2.40 GHz |
| System RAM | 1.0 TiB |
| GPU | NVIDIA A100-SXM4-80GB |
| NVIDIA driver | 575.57.08 |
| CUDA version | CUDA 11.8 |
| Python | 3.10 |

```bash
conda env create -f environment/environment.yml
conda activate uhi-e3llm
```

Rendering the geographical map panel Fig. 2(d–f) additionally uses a headless
PyQGIS environment (see [resources/RESOURCES.md](resources/RESOURCES.md)).

## Recommended environment for the demo

A representative normal desktop configuration for the resource-limited demo
is:

- 64-bit Linux, or Windows 11 with WSL2;
- an 8-core or better desktop CPU;
- 32 GB system RAM;
- an NVIDIA GeForce RTX 5060 Ti with 16 GB VRAM;
- at least 50 GB of free SSD space.

This configuration is intended for running the
DeepSeek-R1-Distill-Qwen-1.5B workflow.

## Dataset

The complete processed dataset is published under CC BY 4.0:

- DOI: <https://doi.org/10.5281/zenodo.23637656>
- File: `Dataset.zip`

Download `Dataset.zip` from Zenodo and extract the archive. Place the extracted
`train/`, `valid/`, `city_metrics/`, `regional_folds/`, and
`explanation_samples/` directories directly under this repository's `data/`
directory.

Use the released city and regional-fold manifests to reproduce the reported
experiments. The preprocessing and city-sampling scripts are provided for
rebuilding the dataset; they are not required when using the processed release.

Each city Arrow dataset contains one record with `year_month` and `values`.
`values` is a time-by-24-channel tensor; `year_month` contains the corresponding
YYYYMM values. The training sequence covers 2003-01 through 2017-12, and the
validation sequence covers 2018-01 through 2020-12. The training and evaluation
readers create the 12-month histories and next-month UHI targets from these
sequences.

Figure plotting data for Figs. 2–6 and Supplementary Figs. 1–2 are provided under
`data/figures/` and can be plotted without downloading `Dataset.zip`.

## Base model

```bash
huggingface-cli download deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --local-dir model/deepseek-8b \
  --local-dir-use-symlinks False
```

## Released model adapters

The trained LoRA adapters are available from [Kurofu/UHI_E3LLM](https://huggingface.co/Kurofu/UHI_E3LLM).

Download the adapter collection into the code-repository root:

```bash
huggingface-cli download Kurofu/UHI_E3LLM \
  --local-dir Deepseek8b_Adapters \
  --local-dir-use-symlinks False
```

The released artifacts are organized as follows:

```text
Deepseek8b_Adapters/
|-- sft/checkpoint-epoch0/ ... checkpoint-epoch4/
|-- SFT_fusion/
|-- ppo/epoch0/
|-- ppo/epoch1/
|-- distillation/epoch0/
|-- distillation/epoch1/
`-- run_all_stage_inference.sh
```

After downloading the processed dataset and base model, run the evaluation script with:

```bash
conda activate uhi-e3llm
GPU_ID=0 bash Deepseek8b_Adapters/run_all_stage_inference.sh
```

## Typical installation time

- environment creation and Python-package installation: approximately
  **10–30 minutes** on a typical broadband-connected desktop;
- repository download: usually **less than 5 minutes**;
- model download: approximately **30–120 minutes**, depending on the selected
  model, network bandwidth, connection stability, and Hugging Face server
  availability.


## Main pipeline

```bash
conda activate uhi-e3llm

bash scripts/run_sft.sh
bash scripts/run_lora_fusion.sh
bash scripts/run_ppo.sh
bash scripts/run_explanation_distillation.sh
bash scripts/run_main_evaluation.sh
bash scripts/run_efficiency_measurement.sh
```

Training `Total` is the sum of SFT, PPO, and student explanation distillation
for both policy epochs.

## Expected output

With the default paths, the complete pipeline produces the following main
artifacts. Individual output roots can be changed through the environment
variables accepted by the corresponding workflow scripts.

```text
data/explanation_samples/
|-- sample_1.txt
|-- ...
`-- sample_900.txt

model_adapters/
|-- SFT/deepseek-8b/
|   |-- checkpoint-epoch0/
|   |-- ...
|   `-- checkpoint-epoch4/
|-- merged/deepseek-8b/
|-- PPO/deepseek-8b_merged__Global500/
|   |-- epoch0/
|   `-- epoch1/
`-- explanation_distilled/deepseek-8b_merged__Global500/
    |-- epoch0/
    `-- epoch1/

model/
|-- deepseek-8b_merged__Global500/
|-- deepseek-8b_merged__Global500_PPO_epoch0_merged/
`-- deepseek-8b_merged__Global500_PPO_epoch1_merged/

outputs/
|-- lora_fusion/
|-- ppo_train_baseline/
|-- main_ensemble/
|   |-- epoch0/
|   |-- epoch1/
|   `-- ensemble/
|-- efficiency/
|   |-- raw/
|   `-- efficiency_measurements.csv
|-- tables/
|   |-- table1_main_performance.csv
|   |-- table2_leave_one_region_out.csv
|   `-- table3_ablation.csv
`-- figures/
    |-- Fig2/
    |-- Fig3/
    |-- Fig4/
    |-- Fig5/
    |-- Fig6/
    |-- SuppFig1/
    `-- SuppFig2/

logs/
`-- <workflow-name>.log
```

## Leave-one-region-out evaluation

```bash
bash scripts/run_leave_one_region_out.sh
```

## Ablation workflows

```bash
bash scripts/run_module_ablations.sh
bash scripts/run_component_ablations.sh
```

## Uncertainty workflows

```bash
bash scripts/run_city_bootstrap.sh
bash scripts/run_independent_calibration.sh
```

## Sensitivity workflows

```bash
bash scripts/run_ppo_penalty_sensitivity.sh
bash scripts/run_lora_similarity_threshold.sh
```

## Table reproduction

```bash
# Table 1: main test-set and city-size comparison
bash scripts/run_tables.sh table1

# Table 2: leave-one-region-out comparison
bash scripts/run_tables.sh table2

# Table 3: module- and component-level ablations
bash scripts/run_tables.sh table3

# Rebuild all three after all experiments are complete
bash scripts/run_tables.sh all
```

Table 1 requires `run_main_evaluation.sh`; Table 2 requires
`run_leave_one_region_out.sh`; Table 3 requires the main evaluation and both
ablation workflows. Comparative baseline references are listed in
[baseline/README.md](baseline/README.md).

## Figure reproduction

The plotting scripts in `scripts/figures/` reproduce **Figs. 2(a–h), 3(a–e),
4(a–c), 5(a,c), 6(b–d), and Supplementary Figs. 1(a,b) and 2(a–e)** using the
data in `data/figures/`.

Generating the geographical map panels (**Figs. 2(d–f), 3(c–e), 4(a), and
6(b–d)**) requires downloading the external base-map files specified in
[resources/RESOURCES.md](resources/RESOURCES.md). All other panels run directly
from `data/figures/`.

```bash
conda activate uhi-e3llm
bash scripts/run_figures.sh
```

To include the headless QGIS panel **Fig. 2(d–f)**, pass the QGIS conda
environment prefix via `QGIS_ENV`:

```bash
QGIS_ENV=/path/to/conda/envs/qgis bash scripts/run_figures.sh
```

All generated PDF and PNG figures are written to `outputs/figures/` (override
with `FIGURE_DIR=/path/to/out`).

## Evaluation workflows

The following table maps the executable workflows to the experiments, tables, and figures reported in the manuscript.

| Workflow | Experiment or analysis | Corresponding manuscript item |
|---|---|---|
| `scripts/run_main_evaluation.sh` | UHI-E3LLM evaluation on the 100 unseen test cities | Table 1; Fig. 3(a–e) |
| `scripts/run_leave_one_region_out.sh` | Six-region holdout evaluation | Table 2; Fig. 6(b–d) |
| `scripts/run_module_ablations.sh` | Module-level ablations | Table 3 |
| `scripts/run_component_ablations.sh` | Component-level ablations | Table 3 |
| `scripts/run_case_study_outputs.sh` | Five-city predictions and LIME analysis | Fig. 5(a,c) |
| `scripts/run_city_bootstrap.sh` | City-level bootstrap confidence intervals | Supplementary Fig. 2(a) |
| `scripts/run_independent_calibration.sh` | Calibration-derived error radii and test-set coverage | Supplementary Fig. 2(b) |
| `scripts/run_efficiency_measurement.sh` | Training-time and inference-time measurements | Supplementary Fig. 2(c,d) |
| `scripts/run_ppo_penalty_sensitivity.sh` | PPO invalid-output penalty sensitivity | Supplementary Fig. 2(e) |
| `scripts/run_lora_similarity_threshold.sh` | Adapter cosine similarities and threshold screening | LoRA adapter-fusion analysis |
| `scripts/run_tables.sh` | Assemble the main, regional, and ablation results | Tables 1–3 |
| `scripts/run_figures.sh` | Reproduce manuscript figures | Figs. 2(a–h), 3(a–e), 4(a–c), 5(a,c), 6(b–d), and Supplementary Figs. 1(a,b), 2(a–e) |

## API key handling

The released `data/explanation_samples/sample_*.txt` files are consumed
directly by the default distillation workflow and do not require API access.
Regenerating those samples, or constructing fold-specific explanation data,
uses an OpenAI-compatible Chat Completions API. Set the API key, endpoint,
and teacher model through environment variables:

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"
export EXPLANATION_API_MODEL="gpt-6.1-sol"
```

API access is not required for numerical inference when the model and adapter
checkpoints are available locally.

For reproducing the CARTO Positron 3D error maps in **Fig. 3(c–e)**, provide a
CARTO Basemaps API key via `CARTO_BASEMAP_KEY` (or save it in
`~/.carto_basemap_key`) as detailed in [resources/RESOURCES.md](resources/RESOURCES.md).

## Estimated runtime on the recommended demo configuration

The following estimates assume the resource-limited demo configuration:
an NVIDIA GeForce RTX 5060 Ti with 16 GB VRAM, 32 GB system RAM, an
8-core or better CPU, and SSD storage. The estimates apply to the 1.5B
workflow.

| Stage | Estimated runtime |
|---|---:|
| SFT | 8–14 h |
| LoRA adapter merging | 1–5 min |
| PPO training | 28–48 h |
| Explanation-text distillation | 10–30 min |
| Inference and explanation generation | 1–3 h |

## License

UHI-E3LLM is released under the MIT License.
