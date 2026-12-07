# Calibrated LLM Causal Discovery

Research code for **“From Causal Plausibility to Causal Reliability: Evaluating
LLMs as Calibrated Direct Causal-Edge Classifiers,”** published at the IEEE
International Conference on Big Data (IEEE BigData).

This project studies whether large language models can infer **directed causal
edges** from domain descriptions and variable definitions—and whether their
confidence estimates indicate when those predictions are reliable.

<img width="100%" alt="Calibration pipeline" src="https://github.com/user-attachments/assets/958e22dd-20ee-4f61-903d-6febd220a51b" />

## What the project does

Given a causal graph with variables `A` and `B`, the pipeline asks the model:
**Does `A` directly cause `B`?** It generates ordered variable pairs, prompts
selected Hugging Face models, parses each Yes/No answer and confidence, and
compares predictions with the graph's ground-truth edges. The graph itself is
not shown to the model.

The experiments compare five prompt strategies and assess both prediction
quality and confidence calibration:

- Zero-shot and metadata-enriched zero-shot
- Chain-of-thought
- Few-shot and few-shot chain-of-thought
- Verbalized, token-probability, cross-prompt, and cross-model confidence

The repository also includes an auxiliary contamination experiment for checking
whether models may recall dataset nodes or graph structure.

## Pipeline

| Stage | Script | Purpose |
| --- | --- | --- |
| Inference | `experiment.py` | Run configured models and save raw predictions |
| Evaluation | `evaluation.py` | Compute edge-level and graph-level metrics |
| Calibration | `calibration.py` | Compare confidence signals with correctness |
| Contamination checks | `contamination_experiment.py` | Run node and optional structure-recall checks |

Evaluation reports metrics such as accuracy, F1, MCC, AUROC, Brier score, parse
success rate, and structural Hamming distance (SHD). Calibration summaries
include expected calibration error (ECE) and Brier score.

## Getting started

### Requirements

Use Python 3.10 or later. A CUDA-capable GPU is strongly recommended; model
memory requirements vary substantially by model. Some Hugging Face models may
also require accepting their access terms.

```bash
git clone https://github.com/aamitssharma07/calibrated-llm-causal-discovery.git
cd calibrated-llm-causal-discovery

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For gated Hugging Face models, set `HF_TOKEN` in your environment or in a
local `.env` file.

### Configure an experiment

Edit [`config.yaml`](config.yaml) to choose datasets, prompts, models, and
inference settings. Model names must match entries in [`models.py`](models.py).
For a quick smoke test, use the included two-node dataset and a model available
to you:

```yaml
datasets:
  - dataset/small/dummy_two_node.json
prompts:
  - few_shot
models:
  - Phi-4
```

The dummy dataset produces two ordered pairs. Start inference with:

```bash
python experiment.py
```

The run creates a `run_id` and saves per-prompt CSVs under
`results/run_<run_id>/`, along with a configuration snapshot. Update
`evaluation.run_ids` and `calibration.run_ids` in `config.yaml` with the run ID,
then process the saved results:

```bash
python evaluation.py
python calibration.py
```

To run the auxiliary contamination checks, configure the `contamination`
section and use:

```bash
python contamination_experiment.py
```

## Data and outputs

Each dataset under [`dataset/`](dataset/) contains a domain description,
variable definitions, and a directed edge list. Inference uses the description
and variable definitions; the edge list is used only to create ground-truth
labels.

Raw per-run predictions are written to:

```text
results/run_<run_id>/<dataset>/<model>/<prompt>.csv
```

Evaluation and calibration outputs are saved under
`results/evaluated_results/` and `results/calibrated_results/`, respectively.
Edit their `output_dir` and `run_ids` settings in `config.yaml` as needed.

See [`PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md) for the dataset format, prompt
design, inference details, and output fields.

## Citation

If you use this code or build on this work, please cite the paper:

```bibtex
@inproceedings{kumar2026causalreliability,
  title     = {From Causal Plausibility to Causal Reliability: Evaluating LLMs as Calibrated Direct Causal-Edge Classifiers},
  author    = {Amit Kumar and Elnur Adl Zarabi and Suranjana Trivedy and Zhiqian Chen and Lei Zhang and Kaiqun Fu and Taoran Ji},
  booktitle = {IEEE International Conference on Big Data (IEEE BigData)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2608.23660}
}
```

## Tests

```bash
python -m unittest test_parser.py
python -m py_compile experiment.py inference.py evaluation.py calibration.py parser.py models.py
```
