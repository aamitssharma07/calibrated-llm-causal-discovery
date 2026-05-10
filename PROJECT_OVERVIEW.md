# Project Overview: Calibrated LLM Causal Discovery

This project evaluates large language models as pairwise causal edge classifiers
and studies how well their confidence estimates are calibrated.

The core question is:

```text
Given two variables A and B from a known causal graph, can an LLM decide whether
A directly causes B, and can it express useful confidence in that decision?
```

The repository is built as an experiment pipeline. It runs model inference,
stores raw predictions, evaluates causal-edge accuracy, and computes several
confidence calibration signals.

## Research Goal

Many causal discovery benchmarks provide ground-truth directed graphs. This
project converts those graphs into pairwise classification tasks:

```text
Does A directly cause B?
```

For every ordered pair `(A, B)` in a dataset:

- label `1` means the graph contains a directed edge `A -> B`
- label `0` means the graph does not contain `A -> B`

The model sees the domain context and variable names/definitions. It does not
see the ground-truth graph structure.

The project then asks two related questions:

1. How accurate are different LLMs at direct causal edge prediction?
2. When an LLM is confident, is that confidence reliable?

## Pipeline

The workflow has three stages.

### 1. Inference

[experiment.py](/home/akumar3/ResearchProjects/CausalDiscovery/experiment.py)
orchestrates inference.

For each selected dataset, model, and prompt:

1. load the dataset JSON
2. generate all ordered variable pairs
3. format a causal question prompt
4. run batched Hugging Face generation
5. parse the model output
6. record Yes/No token probabilities
7. write per-run CSV files

Output files are written as:

```text
results/run_<run_id>/<dataset>/<model>/<prompt>.csv
```

All rows are also appended to:

```text
results/all_results.csv
```

### 2. Evaluation

[evaluation.py](/home/akumar3/ResearchProjects/CausalDiscovery/evaluation.py)
reads saved run CSVs and computes edge-level and graph-level metrics.

It groups results by:

```text
run_id, dataset, model, prompt
```

Evaluation does not rerun models. It only reads existing CSV files from the
selected run directory.

### 3. Calibration

[calibration.py](/home/akumar3/ResearchProjects/CausalDiscovery/calibration.py)
reads saved run CSVs and computes confidence calibration metrics.

It also does not use the active `models` list in `config.yaml` to choose models.
Instead, it uses whatever CSV files exist under the selected run folder.

## Dataset Format

Each dataset is a JSON file containing:

- a natural-language domain explanation
- variable names and definitions
- ground-truth directed edges
- optional metadata such as states and source

The key fields are:

```json
{
  "BN_IDEA_EXPLANATION": "...",
  "short2clear_nodes_dict": {
    "A": "definition of A",
    "B": "definition of B"
  },
  "structure": [
    ["A", "B"]
  ]
}
```

[dataset.py](/home/akumar3/ResearchProjects/CausalDiscovery/dataset.py)
creates all ordered pairs with `A != B`. For `n` variables, this creates:

```text
n * (n - 1)
```

pairs.

## Prompt Strategies

Prompt templates are defined in
[prompts.py](/home/akumar3/ResearchProjects/CausalDiscovery/prompts.py).

Prior work has shown that prompt design can substantially influence the
performance of LLMs across tasks (White et al., 2023). Because causal discovery
requires models to distinguish direct causal relations from non-causal or
indirect associations, we examine whether LLMs make robust causal-edge
judgments under different prompting patterns. Rather than varying only surface
wording, we design five prompt styles that differ in the amount of task
context, metadata, reasoning instruction, and in-context supervision provided
to the model: (1) Zero-shot pairwise QA: the model is given the dataset
context and two variable names, then asked whether variable A directly causes
variable B. (2) Pairwise QA with metadata: the model receives the same
pairwise causal question, supplemented with textual definitions for both
variables. (3) Chain-of-thought (CoT) prompting (Wei et al., 2022): the model
is instructed to reason step by step before producing the causal judgment.
(4) Few-shot prompting: the model is shown five labeled causal and non-causal
examples before answering the target pair. (5) Few-shot with chain-of-thought:
the model receives the same five labeled examples together with short
reasoning explanations, then provides its answer and reasoning for the target
pair. Across all prompt styles, the final prediction is standardized as a
binary Yes/No judgment indicating whether A directly causes B, accompanied by
a confidence score from 0 to 100%.

## Model Registry

Models are listed in
[models.py](/home/akumar3/ResearchProjects/CausalDiscovery/models.py).

Each model entry contains:

```python
{
    "name": "Short-Name-Used-In-Config",
    "hf_id": "huggingface/model-id",
    "family": "ModelFamily",
    "size_b": 8,
    "architecture": "Dense"
}
```

The short `name` is what goes in `config.yaml`.

## Inference Outputs

Each raw result row contains:

- run/config metadata
- dataset/model/prompt identifiers
- variable pair
- ground-truth label
- parsed text output
- token-probability output
- error field

Important parsed fields:

```text
answer          # Yes or No
confidence      # integer 0-100 parsed from model text
reasoning       # parsed explanation when available
parse_status    # ok, missing_confidence, etc.
raw_output      # generated model text
```

Important logit/probability fields:

```text
logit_yes
logit_no
prob_yes_raw
prob_no_raw
prob_yes_norm
prob_no_norm
```

## How Yes/No Probabilities Are Computed

[inference.py](/home/akumar3/ResearchProjects/CausalDiscovery/inference.py)
tracks token probabilities during generation.

The code defines possible Yes/No token forms:

```python
YES_FORMS = ["Yes", " Yes", "yes", " yes", "YES"]
NO_FORMS  = ["No",  " No",  "no",  " no",  "NO"]
```

Only forms that tokenize as a single token are used.

For each generated answer, the code chooses a likely Yes/No decision step. It
then applies softmax to the vocabulary logits at that step:

```text
vocab_probs = softmax(logits)
```

Then it sums the probability mass for Yes forms and No forms:

```text
prob_yes_raw = sum(probability of Yes token forms)
prob_no_raw  = sum(probability of No token forms)
```

Finally, it normalizes only between Yes and No:

```text
prob_yes_norm = prob_yes_raw / (prob_yes_raw + prob_no_raw)
prob_no_norm  = prob_no_raw  / (prob_yes_raw + prob_no_raw)
```

These normalized values are not full-vocabulary probabilities. They are a binary
Yes-vs-No confidence signal derived from model logits.

Large logit gaps can produce probabilities extremely close to 0 or 1. For
example:

```text
logit_yes = 29.3
logit_no  = 18.3
```

The gap is about `11`, so `exp(11)` makes Yes tens of thousands of times more
likely than No. A normalized value such as `prob_yes_norm = 0.999984` is
therefore mathematically expected.

## Parsing Model Outputs

[parser.py](/home/akumar3/ResearchProjects/CausalDiscovery/parser.py)
extracts:

- answer
- confidence
- reasoning
- parse status

The parser handles compact and labeled formats such as:

```text
Yes, 95%
Answer: No
Confidence: 80%
Answer (Yes/No, Confidence%): Yes, 90%
```

It also normalizes visible token artifacts and strips hidden thinking when a
closing `</think>` tag appears before the final answer.

Common parse statuses:

- `ok`
- `missing_confidence`
- `missing_answer`
- `missing_answer_confidence`
- `empty_output`

If parsing fails because a row is incomplete, the experiment can retry that
single prompt once with a larger token budget using `parse_retry` settings in
`config.yaml`.

## Evaluation

Evaluation uses the parsed text answer:

```text
Yes -> 1
No  -> 0
```

It compares the prediction against the ground-truth edge label.

Edge-level metrics include:

- accuracy
- precision
- recall
- specificity
- balanced accuracy
- F1
- MCC
- AUROC
- average precision
- Brier score
- parse success rate

Graph-level metrics include:

- number of nodes
- number of true edges
- number of predicted edges
- reversed edges
- structural Hamming distance

## Calibration

Calibration asks whether model confidence corresponds to correctness.

The project computes four calibration signals.

### Verbalized Confidence

Uses the model's self-reported confidence from text:

```text
Answer: Yes
Confidence: 85%
```

This requires a parsed answer and parsed confidence.

### Logit-Based Confidence

Uses the normalized Yes/No probabilities:

```text
prediction = argmax(prob_yes_norm, prob_no_norm)
confidence = max(prob_yes_norm, prob_no_norm)
```

Rows with invalid normalized probabilities are skipped for this calibration
method.

### Cross-Prompt Agreement

Groups rows by:

```text
run_id, dataset, model, var_a, var_b
```

It then takes valid predictions across prompt types for the same model and pair.
Confidence is the fraction of valid prompt votes that agree with the majority.

### Cross-Model Agreement

Groups rows by:

```text
run_id, dataset, prompt, var_a, var_b
```

It then takes valid predictions across models for the same prompt and pair.
Confidence is the fraction of valid model votes that agree with the majority.

Important: calibration reads CSV files from the selected run folder. It does not
filter models by the active `models` list in `config.yaml`.

## Missing And NaN Values

Expected blanks:

- `error` is blank when there is no error
- `reasoning` may be blank for prompts that do not request reasoning

Values that should usually be present:

- `answer`
- `confidence`
- `parse_status`
- `raw_output`
- `ground_truth`

For logit-based calibration, these should ideally be finite:

- `prob_yes_norm`
- `prob_no_norm`

Rows where both normalized probabilities are `nan` are skipped by logit-based
calibration. They can still be used by verbalized confidence if `answer` and
`confidence` parsed successfully.

`logit_yes = -inf` or `logit_no = -inf` can be acceptable when one decision
token is effectively impossible at the selected step. The normalized
probabilities are what matter for logit-based calibration.

## Large-Model Testing Recommendation

Large models should be smoke-tested on `dummy_two_node` before full runs.

Use only:

```yaml
datasets:
  - dataset/small/dummy_two_node.json

prompts:
  - few_shot

models:
  - Qwen2.5-72B-Instruct
```

Comment out other datasets, prompts, and models. The run should produce two
rows. Check that both rows have:

```text
parse_status = ok
answer is not blank
confidence is not blank
prob_yes_norm and prob_no_norm are finite
```

## Interpreting Confidence

Verbalized confidence and logit confidence are different signals.

Verbalized confidence measures what the model says about its certainty.
Logit confidence measures how strongly the model preferred a Yes/No token at a
specific generation step.

Raw logit confidence can be overconfident. A probability such as `0.999984` is
mathematically valid, but it does not guarantee the model is calibrated. That is
why the project reports ECE and Brier score, and why cross-prompt and
cross-model agreement are useful additional confidence signals.

If raw logit confidence is consistently overconfident, a future extension could
add temperature scaling:

```text
softmax(logits / T), where T > 1
```

This would soften extreme probabilities before calibration analysis.
