# Calibrated LLM Causal Discovery

This repository provides a research pipeline for evaluating large language models on pairwise causal edge detection and for analyzing their confidence calibration.

The project supports:

- multiple datasets stored as causal graph JSON files
- multiple prompting strategies
- multiple LLM families and sizes
- raw prediction logging
- edge-level and graph-level evaluation
- four calibration methods:
  - verbalized confidence
  - logit-based confidence
  - cross-prompt agreement confidence
  - cross-model agreement confidence

The current workflow is:

1. run raw LLM inference
2. save structured result CSVs
3. run evaluation on saved results
4. run calibration analysis on saved results

## Repository Structure

```text
.
├── calibration.py          # calibration pipeline
├── config.yaml             # main experiment, evaluation, calibration config
├── dataset.py              # dataset loading and pair generation
├── dataset/                # dataset JSON files
├── evaluation.py           # evaluation pipeline
├── experiment.py           # main experiment runner
├── inference.py            # model loading and batched generation
├── models.py               # model registry
├── output.py               # result writing utilities
├── parser.py               # raw output parser
├── prompts.py              # prompt templates
├── requirements.txt
├── results/                # generated outputs
└── test_parser.py          # parser tests
```

## What The Pipeline Does

For each selected dataset:

1. load node definitions and ground-truth directed edges
2. generate all ordered variable pairs `(A, B)`
3. ask each selected model whether `A` directly causes `B`
4. parse the model output into:
   - answer
   - confidence
   - reasoning
5. record Yes/No token probabilities
6. save raw results
7. compute evaluation metrics
8. compute calibration metrics

## Requirements

- Python 3.10 or newer is recommended
- access to the Hugging Face models you want to use
- GPU strongly recommended for running the models in this repo

Python dependencies are listed in [requirements.txt](/home/akumar3/ResearchProjects/CausalDiscovery/requirements.txt).

## 1. Clone The Repository

```bash
git clone https://github.com/aamitssharma07/calibrated-llm-causal-discovery.git
cd calibrated-llm-causal-discovery
```

If your default branch is `main`, clone normally. If you are working from an older `master` branch, Git will still check out the repository correctly.

## 2. Create And Activate A Virtual Environment

Using `venv`:

```bash
python3 -m venv venv
source venv/bin/activate
```

You should now see something like:

```bash
(venv) user@machine:~/...$
```

## 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs:

- `torch`
- `transformers`
- `accelerate`
- `pyyaml`
- `python-dotenv`
- `pandas`

## 4. Set Up Hugging Face Access

Some models require gated access or a valid Hugging Face token.

Create a `.env` file in the repository root:

```bash
HF_TOKEN=your_huggingface_token_here
```

The code reads this token automatically in [inference.py](/home/akumar3/ResearchProjects/CausalDiscovery/inference.py).

If you use gated model families such as Llama or some commercial checkpoints, make sure:

- your Hugging Face account has been granted access
- the token has permission to download those models

## 5. Configure The Experiment

All experiment settings live in [config.yaml](/home/akumar3/ResearchProjects/CausalDiscovery/config.yaml).

The main sections are:

- `datasets`
- `prompts`
- `models`
- `inference`
- `prompt_max_tokens`
- `model_overrides`
- `parse_retry`
- `evaluation`
- `calibration`

### Datasets

Choose which dataset JSON files to run:

```yaml
datasets:
  - dataset/small/dummy_two_node.json
```

The dummy dataset is useful for smoke testing because it produces only 2 ordered pairs.

### Prompts

Available prompt types:

```yaml
prompts:
  - zero_shot
  - zero_shot_metadata
  - chain_of_thought
  - few_shot
  - few_shot_chain_of_thought
```

### Models

Choose one or more model names from [models.py](/home/akumar3/ResearchProjects/CausalDiscovery/models.py):

```yaml
models:
  - Qwen3-4B-Instruct
  - Qwen3-8B-Instruct
  - Gemma-4-E4B-IT
```

### Inference Settings

Example:

```yaml
inference:
  batch_size: 32
  temperature: 1
  repetition_penalty: 1.1
  device: auto
  dtype: bfloat16
```

### Prompt Token Limits

These are upper bounds on generation length:

```yaml
prompt_max_tokens:
  zero_shot: 32
  zero_shot_metadata: 32
  few_shot: 32
  chain_of_thought: 256
  few_shot_chain_of_thought: 256
```

If a model finishes earlier, generation stops earlier. These values are not fixed output lengths.

### Per-Model Overrides

You can override prompt token budgets for specific models:

```yaml
model_overrides:
  DeepSeek-R1-Distill-Qwen-7B:
    prompt_max_tokens:
      zero_shot: 128
      chain_of_thought: 384
```

This is useful when some models need more room to reach the final answer.

### Parse Retry

If the parser cannot recover a usable answer or confidence, the pipeline can rerun that single prompt once with a larger token budget:

```yaml
parse_retry:
  max_new_tokens_multiplier: 2
  max_new_tokens_cap: 1024
```

### Evaluation Run IDs

After inference, [evaluation.py](/home/akumar3/ResearchProjects/CausalDiscovery/evaluation.py) reads saved runs by `run_id`:

```yaml
evaluation:
  run_ids:
    - "20260426_051200"
  output_dir: results/evaluated_results/
```

### Calibration Run IDs

Similarly, [calibration.py](/home/akumar3/ResearchProjects/CausalDiscovery/calibration.py) reads saved runs by `run_id`:

```yaml
calibration:
  run_ids:
    - "20260426_051200"
  output_dir: results/calibrated_results/
```

## 6. Run The Experiment

Run inference:

```bash
python3 experiment.py
```

This will:

- create a timestamped run directory under `results/`
- save a config snapshot
- save one CSV per `(dataset, model, prompt)` combination
- append rows to the master result CSV

At the end you will see a `run_id` like:

```text
run_20260426_051200
```

You can then copy that run ID into the `evaluation.run_ids` and `calibration.run_ids` sections of `config.yaml`.

## 7. Run Evaluation

```bash
python3 evaluation.py
```

This reads the configured run IDs and writes outputs under:

```text
results/evaluated_results/run_<run_id>/
```

### Evaluation Output Structure

```text
results/evaluated_results/
  run_<run_id>/
    evaluation_summary.csv
    <dataset>/
      <model>/
        <prompt>_summary.csv
        <prompt>_evaluated.csv
```

### Evaluation Metrics

The evaluation pipeline computes:

- `accuracy`
- `precision`
- `recall`
- `specificity`
- `balanced_accuracy`
- `f1`
- `mcc`
- `auroc`
- `average_precision`
- `brier_score`
- `parse_success_rate`

It also computes graph-level metrics:

- `n_nodes`
- `n_true_edges`
- `n_pred_edges`
- `reversed_edges`
- `shd`

## 8. Run Calibration

```bash
python3 calibration.py
```

This reads the configured run IDs and writes outputs under:

```text
results/calibrated_results/run_<run_id>/
```

### Calibration Output Structure

```text
results/calibrated_results/
  run_<run_id>/
    calibration_summary.csv
    verbalized_confidence.csv
    logit_based_confidence.csv
    cross_prompt_agreement.csv
    cross_model_agreement.csv
```

### Four Calibration Methods

#### 1. Verbalized Confidence

Uses the model’s parsed self-reported confidence from text output.

Requirements:

- valid parsed `Yes/No`
- valid parsed confidence value

#### 2. Logit-Based Confidence

Uses the model’s Yes/No probability signal from token probabilities.

Current logic:

- derive label from `argmax(prob_yes_norm, prob_no_norm)`
- confidence is `max(prob_yes_norm, prob_no_norm)`

This method is independent of whether the text parser successfully recovered the answer.

#### 3. Cross-Prompt Agreement Confidence

Uses:

- same model
- same variable pair
- different prompt styles

Confidence is the agreement rate across valid prompt votes.

#### 4. Cross-Model Agreement Confidence

Uses:

- same prompt
- same variable pair
- different models

Confidence is the agreement rate across valid model votes.

### Calibration Metrics

Each calibration method is summarized using:

- `accuracy`
- `mean_confidence`
- `auroc`
- `ece_10`
- `brier_score`

## 9. Output Files Produced By The Project

### Raw Experiment Outputs

```text
results/
  run_<run_id>/
    config_snapshot.yaml
    <dataset>/
      <model>/
        <prompt>.csv
```

### Master Result File

```text
results/all_results.csv
```

If the schema changes, the project may write:

```text
results/all_results_v2.csv
results/all_results_v3.csv
```

to avoid corrupting older master files.

## 10. Testing

Run parser tests:

```bash
python3 -m unittest test_parser.py
```

Compile-check key scripts:

```bash
python3 -m py_compile experiment.py inference.py evaluation.py calibration.py parser.py
```

## 11. Typical End-To-End Workflow

```bash
git clone https://github.com/aamitssharma07/calibrated-llm-causal-discovery.git
cd calibrated-llm-causal-discovery

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# add HF_TOKEN to .env

python3 experiment.py

# update evaluation.run_ids and calibration.run_ids in config.yaml

python3 evaluation.py
python3 calibration.py
```

If you initialized the repository locally first and want to attach the remote manually:

```bash
git remote add origin https://github.com/aamitssharma07/calibrated-llm-causal-discovery.git
```

## 12. Smoke Test Large Models On The Dummy Dataset

Before running large models on every dataset, test  large models on the dummy
dataset first. This confirms that the model loads, follows the output format,
and writes calibration-relevant fields correctly.

Edit [config.yaml](/home/akumar3/ResearchProjects/CausalDiscovery/config.yaml)
so only the dummy dataset, one prompt, and the large model you want to test are
uncommented. Comment out the other datasets, prompts, and models.

Example:

```yaml
datasets:
  - dataset/small/dummy_two_node.json

prompts:
  - zero_shot
  - zero_shot_metadata
  - chain_of_thought
  - few_shot
  - few_shot_chain_of_thought

models:
  # Small models
  # - Qwen3-4B-Instruct
  # - Qwen3-8B-Instruct
  # - Gemma-4-E4B-IT
  # - Llama-3.1-8B-Instruct
  # - Ministral-8B-Instruct-2410
  # - Phi-4-Mini-Instruct
  # - DeepSeek-R1-Distill-Qwen-7B
  # - DeepSeek-R1-Distill-Llama-8B

  # Large models
  - Qwen3-32B-Instruct
  - Qwen2.5-72B-Instruct
  - Gemma-4-31B-IT
  - Mixtral-8x7B-Instruct
  - Llama-3.3-70B-Instruct
```

Then run:

```bash
python3 experiment.py
```

For the dummy dataset, each prompt/model combination should produce two rows:

- one row for `Mek -> Erk`
- one row for `Erk -> Mek`

### Expected Values In Raw Result CSVs

For a clean smoke test, these fields should not be blank or `NaN`:

- `answer`
- `confidence`
- `parse_status`
- `raw_output`
- `ground_truth`
- `prob_yes_norm`
- `prob_no_norm`

The expected successful parse status is:

```text
parse_status = ok
```

These blank values are normal:

- `error` is blank when the row has no error
- `reasoning` may be blank for non-reasoning prompts if the model gives only a
  compact answer

These logit values can be normal:

- `logit_yes = -inf` can occur when the selected decision strongly favors `No`
- `logit_no = -inf` can occur when the selected decision strongly favors `Yes`

For later logit-based calibration, the most important fields are:

- `prob_yes_norm`
- `prob_no_norm`

Those two fields should be finite numbers whenever possible. Values such as
`0.999984` and `0.000016` are valid: they mean the model assigned almost all
normalized Yes/No probability mass to one answer.

Problematic rows for calibration are rows where both normalized probabilities
are missing or invalid:

```text
prob_yes_norm = nan
prob_no_norm = nan
```

Rows with `NaN` normalized probabilities are skipped by logit-based calibration,
but they can still be used by verbalized-confidence calibration if `answer` and
`confidence` were parsed successfully.

## 13. Notes On Missing Values

Some rows may still contain partial outputs such as:

- `missing_confidence`
- `missing_answer`
- `missing_answer_confidence`

This usually happens when:

- the model does not follow the requested format
- generation is truncated before the final answer
- the model produces long reasoning without a clean answer line

The pipeline includes:

- stronger model-specific prompting for problematic families
- parser normalization for noisy output artifacts
- a one-time retry for incomplete parses with a larger token budget

Even with these safeguards, some rows may remain incomplete. That is expected in real LLM experiments.

## 14. Troubleshooting

### `ModuleNotFoundError: No module named 'pandas'`

Install dependencies:

```bash
pip install -r requirements.txt
```

### `ModuleNotFoundError: No module named 'torch'`

Install dependencies:

```bash
pip install -r requirements.txt
```

### Hugging Face model download failures

Check:

- your `HF_TOKEN`
- your internet connection
- whether the model requires gated access
- whether your account has permission for that checkpoint

### Git push error: `src refspec main does not match any`

Check your current branch:

```bash
git branch --show-current
```

If your branch is `master`, either push `master`:

```bash
git push -u origin master
```

or rename it:

```bash
git branch -M main
git push -u origin main
```

## 15. Suggested Citation / Project Framing

If you use this repository in a paper, describe it as:

`A research framework for evaluating large language models on pairwise causal edge prediction, structural recovery, and confidence calibration across prompts and models.`
