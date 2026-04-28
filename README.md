# Calibrated LLM Causal Discovery

Research pipeline for evaluating LLMs on pairwise causal edge detection and
confidence calibration.

For each selected causal graph dataset, the pipeline generates ordered variable
pairs `(A, B)`, asks whether `A` directly causes `B`, parses the model answer and
confidence, records Yes/No token probabilities, then computes evaluation and
calibration metrics.

For a detailed explanation of the research design and pipeline internals, see
[PROJECT_OVERVIEW.md](/home/akumar3/ResearchProjects/CausalDiscovery/PROJECT_OVERVIEW.md).

## What Is Included

```text
experiment.py     # runs inference and writes raw CSVs
evaluation.py     # evaluates saved runs
calibration.py    # computes calibration metrics
dataset.py        # loads graph JSONs and creates ordered pairs
inference.py      # Hugging Face model loading and generation
models.py         # model registry
parser.py         # parses answers, confidence, reasoning
prompts.py        # prompt templates
config.yaml       # datasets, prompts, models, run IDs
dataset/          # causal graph JSON files
results/          # generated outputs
```

## Setup

Download or clone the repository from GitHub:

```bash
git clone https://github.com/aamitssharma/calibrated-llm-causal-discovery.git
cd calibrated-llm-causal-discovery
```

Create the environment and install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

GPU access is strongly recommended.

## Configure

Edit [config.yaml](/home/akumar3/ResearchProjects/CausalDiscovery/config.yaml).
The main sections are:

- `datasets`: dataset JSON files to run
- `prompts`: prompt styles
- `models`: model names from [models.py](/home/akumar3/ResearchProjects/CausalDiscovery/models.py)
- `inference`: batch size, temperature, device, dtype
- `parallel_models`: optional multi-GPU model scheduling
- `prompt_max_tokens`: generation budget per prompt type
- `model_overrides`: optional per-model token budgets
- `evaluation.run_ids` and `calibration.run_ids`: saved runs to process

Useful smoke-test config:

```yaml
datasets:
  - dataset/small/dummy_two_node.json

prompts:
  - few_shot

models:
  - Phi-4
```

The dummy dataset has two ordered pairs, so each model/prompt combination writes
two rows.

### Two-GPU Model Parallelism

If you have two GPUs and want to run two models at the same time, enable this in
`config.yaml`:

```yaml
parallel_models:
  enabled: true
  devices:
    - cuda:0
    - cuda:1
```

When enabled, the experiment scheduler assigns one model per listed GPU and
starts the next waiting model as soon as either GPU becomes free.

## Run

Run inference:

```bash
python3 experiment.py
```

This creates:

```text
results/run_<run_id>/config_snapshot.yaml
results/run_<run_id>/<dataset>/<model>/<prompt>.csv
results/all_results.csv
```

Then put the run ID into `config.yaml`:

```yaml
evaluation:
  run_ids:
    - "YYYYMMDD_HHMMSS"

calibration:
  run_ids:
    - "YYYYMMDD_HHMMSS"
```

Run evaluation and calibration:

```bash
python3 evaluation.py
python3 calibration.py
```

## Metrics

Evaluation computes edge-level metrics such as:

- accuracy, precision, recall, specificity
- balanced accuracy, F1, MCC
- AUROC, average precision, Brier score
- parse success rate

It also computes graph-level metrics:

- number of nodes, true edges, predicted edges
- reversed edges
- SHD

Calibration computes:

- verbalized confidence
- logit-based confidence
- cross-prompt agreement confidence
- cross-model agreement confidence

Calibration summaries include:

- accuracy
- mean confidence
- AUROC over correctness
- ECE-10
- Brier score

## Large-Model Smoke Test

Before running large models on all datasets, test them on the dummy dataset.
Comment out all other datasets and models in `config.yaml`.

Example:

```yaml
datasets:
  - dataset/small/dummy_two_node.json

prompts:
  - few_shot

models:
  # Small models
  # - Qwen3-4B-Instruct
  # - Qwen3-8B-Instruct
  # - Gemma-4-E4B-IT
  # - Llama-3.1-8B-Instruct
  # - Ministral-8B-Instruct-2410
  # - Phi-4-Mini-Instruct

  # Large models
  - Qwen2.5-72B-Instruct
  # - Qwen3-32B-Instruct
  # - Gemma-4-31B-IT
  # - Mixtral-8x7B-Instruct
  # - Llama-3.3-70B-Instruct
```

Expected clean raw CSV fields:

- `answer`, `confidence`, `parse_status`, `raw_output`, `ground_truth`
- `prob_yes_norm`, `prob_no_norm`

Expected successful parse:

```text
parse_status = ok
```

Normal blanks:

- `error` is blank when there is no error
- `reasoning` can be blank for prompts that do not ask for reasoning

Normal logit edge cases:

- `logit_yes = -inf` can happen when the selected decision strongly favors `No`
- `logit_no = -inf` can happen when the selected decision strongly favors `Yes`

For logit-based calibration, `prob_yes_norm` and `prob_no_norm` should ideally
be finite. Rows where both are `nan` are skipped by logit-based calibration, but
can still be used by verbalized-confidence calibration if `answer` and
`confidence` parsed successfully.

## Missing Values

Possible parse statuses include:

- `ok`
- `missing_confidence`
- `missing_answer`
- `missing_answer_confidence`
- `empty_output`

Missing answer/confidence usually means the model did not follow the requested
format or generation ended before the final answer. The pipeline includes parser
normalization, hidden-thinking tag cleanup, and a one-time parse retry with
a larger token budget.

## Tests

```bash
python3 -m unittest test_parser.py
python3 -m py_compile experiment.py inference.py evaluation.py calibration.py parser.py models.py
```

## Troubleshooting

Missing packages:

```bash
pip install -r requirements.txt
```

Model download failures:

- check network access
- confirm you can access the selected model files on the machine running the experiment

## Citation / Framing

Use this repository as:

`A research framework for evaluating large language models on pairwise causal edge prediction, structural recovery, and confidence calibration across prompts and models.`
