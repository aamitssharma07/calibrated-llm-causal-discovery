# output.py
# Handles saving experiment results to:
#   - Per-run individual CSVs: results/run_<timestamp>/<dataset>/<model>/<prompt>.csv
#   - Master append-only CSV:  results/all_results.csv  (never overwritten)

import csv
import shutil
from pathlib import Path

# Columns written to every CSV (individual + master)
# Config columns are flattened from the inference block in config.yaml
RESULT_FIELDS = [
    # Run identity
    "run_id",
    # Config snapshot (flattened inference settings)
    "cfg_batch_size", "cfg_temperature",
    "cfg_repetition_penalty", "cfg_max_new_tokens", "cfg_dtype",
    # Experiment dimensions
    "dataset", "model", "prompt",
    # Variable pair
    "var_a", "var_b",
    # Ground truth label
    "ground_truth",
    # --- Text output ---
    "answer",       # Yes/No extracted from generated text
    "confidence",   # confidence % extracted from generated text
    "reasoning",    # reasoning extracted from CoT prompts
    "parse_status", # ok/missing_answer/missing_confidence/etc.
    "raw_output",   # full raw generated text
    # --- Token probability output ---
    "logit_yes",
    "logit_no",
    "prob_yes_raw",
    "prob_no_raw",
    "prob_yes_norm",
    "prob_no_norm",
    # --- Error tracking ---
    "error",        # None if successful, error message if inference/parsing failed
]

MASTER_CSV = "all_results.csv"


def make_run_dir(output_dir: str, run_id: str) -> Path:
    """Create and return the timestamped run directory."""
    run_dir = Path(output_dir) / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_config_snapshot(run_dir: Path, config_path: str):
    """Copy the exact config used for this run into the run directory."""
    shutil.copy(config_path, run_dir / "config_snapshot.yaml")


def get_run_csv_path(run_dir: Path, dataset_name: str, model_name: str, prompt_name: str) -> Path:
    """Build per-run CSV path: run_<id>/<dataset>/<model>/<prompt>.csv"""
    path = run_dir / dataset_name / model_name
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{prompt_name}.csv"


def _write_rows(file_path: Path, rows: list[dict], write_header: bool):
    with open(file_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def _read_header(file_path: Path) -> list[str]:
    with open(file_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        return next(reader, [])


def _master_path_for_schema(output_dir: str) -> Path:
    """Use all_results.csv unless its header belongs to an older schema."""
    output_path = Path(output_dir)
    master_path = output_path / MASTER_CSV
    if not master_path.exists() or _read_header(master_path) == RESULT_FIELDS:
        return master_path

    version = 2
    while True:
        candidate = output_path / f"all_results_v{version}.csv"
        if not candidate.exists() or _read_header(candidate) == RESULT_FIELDS:
            return candidate
        version += 1


def init_run_csv(csv_path: Path):
    """Create per-run CSV with header (overwrite if somehow exists)."""
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        writer.writeheader()


def append_to_master(output_dir: str, rows: list[dict]):
    """Append rows to the master CSV. Creates with header if it doesn't exist yet."""
    master_path = _master_path_for_schema(output_dir)
    write_header = not master_path.exists()
    _write_rows(master_path, rows, write_header=write_header)
    return master_path


def append_rows(csv_path: Path, rows: list[dict]):
    """Append rows to a per-run CSV (header already written by init_run_csv)."""
    _write_rows(csv_path, rows, write_header=False)


def build_cfg_columns(inference_cfg: dict, max_new_tokens: int | None = None) -> dict:
    """Flatten inference config into prefixed columns for every result row."""
    return {
        "cfg_batch_size":         inference_cfg.get("batch_size", 8),
        "cfg_temperature":        inference_cfg.get("temperature", 1),
        "cfg_repetition_penalty": inference_cfg.get("repetition_penalty", 1.1),
        "cfg_max_new_tokens":     max_new_tokens if max_new_tokens is not None else inference_cfg.get("max_new_tokens", 512),
        "cfg_dtype":              inference_cfg.get("dtype", "bfloat16"),
    }
