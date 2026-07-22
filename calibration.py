import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import yaml

from parser import parse_output


SUMMARY_FIELDS = [
    "run_id",
    "calibration_method",
    "dataset",
    "model",
    "prompt",
    "n_total",
    "n_valid",
    "accuracy",
    "mean_confidence",
    "auroc",
    "ece_10",
    "brier_score",
]

VERBAL_FIELDS = [
    "run_id", "dataset", "model", "prompt", "var_a", "var_b", "ground_truth",
    "answer", "confidence", "confidence_score", "prediction_binary", "is_correct",
    "_source_file",
]

LOGIT_FIELDS = [
    "run_id", "dataset", "model", "prompt", "var_a", "var_b", "ground_truth",
    "answer", "prob_yes_norm", "prob_no_norm", "confidence_score",
    "prediction_binary", "is_correct", "_source_file",
]

CROSS_PROMPT_FIELDS = [
    "run_id", "dataset", "model", "var_a", "var_b", "ground_truth",
    "majority_answer", "prediction_binary", "confidence_score",
    "valid_votes", "prompt_votes_used", "is_correct",
]

CROSS_MODEL_FIELDS = [
    "run_id", "dataset", "prompt", "var_a", "var_b", "ground_truth",
    "majority_answer", "prediction_binary", "confidence_score",
    "valid_votes", "model_votes_used", "models_used", "is_correct",
]


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def safe_float(value):
    if value in (None, "", "nan", "NaN", "None"):
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def safe_int(value):
    if value in (None, "", "None"):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None


def is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def round_or_nan(value, digits=6):
    if not is_finite_number(value):
        return math.nan
    return round(value, digits)


def infer_prediction(answer: str | None):
    if not answer:
        return None
    normalized = answer.strip().lower()
    if normalized == "yes":
        return 1
    if normalized == "no":
        return 0
    return None


def answer_text(prediction: int | None):
    if prediction == 1:
        return "Yes"
    if prediction == 0:
        return "No"
    return None


def load_run_rows(results_dir: Path, run_id: str) -> list[dict]:
    run_dir = results_dir / f"run_{run_id}"
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    frames = []
    for csv_path in sorted(run_dir.glob("*/*/*.csv")):
        frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        frame["_source_file"] = str(csv_path)
        frames.append(frame)
    if not frames:
        return []
    return pd.concat(frames, ignore_index=True).to_dict(orient="records")


def prepare_rows(rows: list[dict]) -> list[dict]:
    prepared = []
    for row in rows:
        reparsed = parse_output(row.get("raw_output"))
        answer = row.get("answer") or reparsed["answer"]
        confidence = safe_int(row.get("confidence"))
        if confidence is None:
            confidence = reparsed["confidence"]

        prepared_row = dict(row)
        prepared_row["answer"] = answer
        prepared_row["confidence"] = confidence
        prepared_row["ground_truth"] = safe_int(row.get("ground_truth"))
        prepared_row["prediction_binary"] = infer_prediction(answer)
        prepared_row["prob_yes_norm"] = safe_float(row.get("prob_yes_norm"))
        prepared_row["prob_no_norm"] = safe_float(row.get("prob_no_norm"))
        prepared_row["is_correct"] = (
            prepared_row["prediction_binary"] == prepared_row["ground_truth"]
            if prepared_row["prediction_binary"] is not None and prepared_row["ground_truth"] in (0, 1)
            else None
        )
        prepared.append(prepared_row)
    return prepared


def divide(numerator, denominator):
    if denominator == 0:
        return math.nan
    return numerator / denominator


def rankdata(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def roc_auc_correctness(items: list[dict]):
    valid = [item for item in items if item["is_correct"] is not None and is_finite_number(item["confidence_score"])]
    y_true = [1 if item["is_correct"] else 0 for item in valid]
    y_score = [item["confidence_score"] for item in valid]
    positives = sum(y_true)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return math.nan
    ranks = rankdata(y_score)
    rank_sum_pos = sum(rank for rank, truth in zip(ranks, y_true) if truth == 1)
    return (rank_sum_pos - positives * (positives + 1) / 2.0) / (positives * negatives)


def ece_10(items: list[dict]):
    valid = [item for item in items if item["is_correct"] is not None and is_finite_number(item["confidence_score"])]
    if not valid:
        return math.nan

    total = len(valid)
    error = 0.0
    for idx in range(10):
        lower = idx / 10
        upper = (idx + 1) / 10
        if idx == 9:
            bucket = [item for item in valid if lower <= item["confidence_score"] <= upper]
        else:
            bucket = [item for item in valid if lower <= item["confidence_score"] < upper]
        if not bucket:
            continue
        avg_conf = sum(item["confidence_score"] for item in bucket) / len(bucket)
        avg_acc = sum(1 if item["is_correct"] else 0 for item in bucket) / len(bucket)
        error += (len(bucket) / total) * (avg_conf - avg_acc) ** 2
    return error


def brier_correctness(items: list[dict]):
    valid = [item for item in items if item["is_correct"] is not None and is_finite_number(item["confidence_score"])]
    if not valid:
        return math.nan
    return sum((item["confidence_score"] - (1 if item["is_correct"] else 0)) ** 2 for item in valid) / len(valid)


def summarize_items(items: list[dict], method: str, dataset: str, model: str, prompt: str, run_id: str) -> dict:
    valid = [item for item in items if item["is_correct"] is not None and is_finite_number(item["confidence_score"])]
    accuracy = divide(sum(1 if item["is_correct"] else 0 for item in valid), len(valid))
    mean_conf = divide(sum(item["confidence_score"] for item in valid), len(valid))
    return {
        "run_id": run_id,
        "calibration_method": method,
        "dataset": dataset,
        "model": model,
        "prompt": prompt,
        "n_total": len(items),
        "n_valid": len(valid),
        "accuracy": accuracy,
        "mean_confidence": mean_conf,
        "auroc": roc_auc_correctness(valid),
        "ece_10": ece_10(valid),
        "brier_score": brier_correctness(valid),
    }


def verbalized_items(rows: list[dict]) -> list[dict]:
    items = []
    for row in rows:
        pred = row["prediction_binary"]
        conf = row["confidence"]
        if pred is None or conf is None:
            continue
        item = {
            "run_id": row["run_id"],
            "dataset": row["dataset"],
            "model": row["model"],
            "prompt": row["prompt"],
            "var_a": row["var_a"],
            "var_b": row["var_b"],
            "ground_truth": row["ground_truth"],
            "answer": row["answer"],
            "confidence": conf,
            "confidence_score": conf / 100.0,
            "prediction_binary": pred,
            "is_correct": row["is_correct"],
            "_source_file": row["_source_file"],
        }
        items.append(item)
    return items


def logit_items(rows: list[dict]) -> list[dict]:
    items = []
    for row in rows:
        prob_yes = row["prob_yes_norm"]
        prob_no = row["prob_no_norm"]
        if not is_finite_number(prob_yes) or not is_finite_number(prob_no):
            continue
        pred = 1 if prob_yes >= prob_no else 0
        conf = prob_yes if pred == 1 else prob_no
        item = {
            "run_id": row["run_id"],
            "dataset": row["dataset"],
            "model": row["model"],
            "prompt": row["prompt"],
            "var_a": row["var_a"],
            "var_b": row["var_b"],
            "ground_truth": row["ground_truth"],
            "answer": answer_text(pred),
            "prob_yes_norm": prob_yes,
            "prob_no_norm": prob_no,
            "confidence_score": conf,
            "prediction_binary": pred,
            "is_correct": (
                pred == row["ground_truth"]
                if row["ground_truth"] in (0, 1)
                else None
            ),
            "_source_file": row["_source_file"],
        }
        items.append(item)
    return items


def majority_vote(predictions: list[int]) -> tuple[int | None, float | None]:
    if not predictions:
        return None, None
    counts = Counter(predictions)
    if len(counts) > 1 and counts[0] == counts[1]:
        return None, None
    majority_label, majority_count = counts.most_common(1)[0]
    return majority_label, majority_count / len(predictions)


def cross_prompt_items(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        key = (row["run_id"], row["dataset"], row["model"], row["var_a"], row["var_b"])
        groups[key].append(row)

    items = []
    for key, grouped in groups.items():
        predictions = [row["prediction_binary"] for row in grouped if row["prediction_binary"] is not None]
        pred, confidence = majority_vote(predictions)
        if pred is None or confidence is None:
            continue
        sample = grouped[0]
        item = {
            "run_id": key[0],
            "dataset": key[1],
            "model": key[2],
            "var_a": key[3],
            "var_b": key[4],
            "ground_truth": sample["ground_truth"],
            "majority_answer": answer_text(pred),
            "prediction_binary": pred,
            "confidence_score": confidence,
            "valid_votes": len(predictions),
            "prompt_votes_used": len(predictions),
            "is_correct": pred == sample["ground_truth"] if sample["ground_truth"] in (0, 1) else None,
        }
        items.append(item)
    return items


def cross_model_items(rows: list[dict], run_id: str = "ALL_SELECTED_RUNS") -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        key = (row["dataset"], row["prompt"], row["var_a"], row["var_b"])
        groups[key].append(row)

    items = []
    for key, grouped in groups.items():
        predictions_by_model = {}
        for row in grouped:
            if row["prediction_binary"] is None:
                continue
            predictions_by_model.setdefault(row["model"], row["prediction_binary"])
        models_used = sorted(predictions_by_model)
        predictions = [predictions_by_model[model] for model in models_used]
        pred, confidence = majority_vote(predictions)
        if pred is None or confidence is None:
            continue
        sample = grouped[0]
        item = {
            "run_id": run_id,
            "dataset": key[0],
            "prompt": key[1],
            "var_a": key[2],
            "var_b": key[3],
            "ground_truth": sample["ground_truth"],
            "majority_answer": answer_text(pred),
            "prediction_binary": pred,
            "confidence_score": confidence,
            "valid_votes": len(predictions),
            "model_votes_used": len(predictions),
            "models_used": ";".join(models_used),
            "is_correct": pred == sample["ground_truth"] if sample["ground_truth"] in (0, 1) else None,
        }
        items.append(item)
    return items


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    for field in fieldnames:
        if field not in frame.columns:
            frame[field] = pd.NA
    frame = frame[fieldnames]
    frame.to_csv(path, index=False)


def select_run_ids(config: dict, cli_run_ids: list[str] | None) -> list[str]:
    if cli_run_ids:
        return cli_run_ids
    calibration_cfg = config.get("calibration", {})
    run_ids = calibration_cfg.get("run_ids", [])
    if run_ids:
        return [str(run_id) for run_id in run_ids]
    results_dir = Path(config.get("output_dir", "results/"))
    return sorted(
        path.name.removeprefix("run_")
        for path in results_dir.glob("run_*")
        if path.is_dir()
    )


def summarize_verbalized(items: list[dict], run_id: str) -> list[dict]:
    groups = defaultdict(list)
    for item in items:
        groups[(item["dataset"], item["model"], item["prompt"])].append(item)
    return [
        summarize_items(grouped, "verbalized_confidence", dataset, model, prompt, run_id)
        for (dataset, model, prompt), grouped in sorted(groups.items())
    ]


def summarize_logit(items: list[dict], run_id: str) -> list[dict]:
    groups = defaultdict(list)
    for item in items:
        groups[(item["dataset"], item["model"], item["prompt"])].append(item)
    return [
        summarize_items(grouped, "logit_based_confidence", dataset, model, prompt, run_id)
        for (dataset, model, prompt), grouped in sorted(groups.items())
    ]


def summarize_cross_prompt(items: list[dict], run_id: str) -> list[dict]:
    groups = defaultdict(list)
    for item in items:
        groups[(item["dataset"], item["model"])].append(item)
    return [
        summarize_items(grouped, "cross_prompt_agreement_confidence", dataset, model, "ALL_PROMPTS", run_id)
        for (dataset, model), grouped in sorted(groups.items())
    ]


def summarize_cross_model(items: list[dict], run_id: str) -> list[dict]:
    groups = defaultdict(list)
    for item in items:
        groups[(item["dataset"], item["prompt"])].append(item)
    return [
        summarize_items(grouped, "cross_model_agreement_confidence", dataset, "ALL_MODELS", prompt, run_id)
        for (dataset, prompt), grouped in sorted(groups.items())
    ]


def main():
    parser = argparse.ArgumentParser(description="Compute calibration metrics from saved causal-discovery runs.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--run-id", action="append", dest="run_ids", help="Specific run_id to calibrate.")
    args = parser.parse_args()

    config = load_config(args.config)
    results_dir = Path(config.get("output_dir", "results/"))
    calibration_cfg = config.get("calibration", {})
    output_dir = Path(calibration_cfg.get("output_dir", "results/calibrated_results/"))
    run_ids = select_run_ids(config, args.run_ids)

    if not run_ids:
        raise SystemExit("No run IDs selected for calibration.")

    all_rows = []

    for run_id in run_ids:
        raw_rows = load_run_rows(results_dir, run_id)
        rows = prepare_rows(raw_rows)
        all_rows.extend(rows)

        verbal = verbalized_items(rows)
        logit = logit_items(rows)
        cross_prompt = cross_prompt_items(rows)

        summary_rows = []
        summary_rows.extend(summarize_verbalized(verbal, run_id))
        summary_rows.extend(summarize_logit(logit, run_id))
        summary_rows.extend(summarize_cross_prompt(cross_prompt, run_id))
        for row in summary_rows:
            for field in SUMMARY_FIELDS:
                if isinstance(row.get(field), float):
                    row[field] = round_or_nan(row[field])

        run_dir = output_dir / f"run_{run_id}"
        write_csv(run_dir / "calibration_summary.csv", summary_rows, SUMMARY_FIELDS)
        write_csv(run_dir / "verbalized_confidence.csv", verbal, VERBAL_FIELDS)
        write_csv(run_dir / "logit_based_confidence.csv", logit, LOGIT_FIELDS)
        write_csv(run_dir / "cross_prompt_agreement.csv", cross_prompt, CROSS_PROMPT_FIELDS)

        print(f"Run {run_id} calibrated:")
        print(f"  verbalized rows   : {len(verbal)}")
        print(f"  logit rows        : {len(logit)}")
        print(f"  cross-prompt rows : {len(cross_prompt)}")
        print(f"  output            : {run_dir}")

    combined_run_id = "ALL_SELECTED_RUNS"
    cross_model = cross_model_items(all_rows, run_id=combined_run_id)
    cross_model_summary = summarize_cross_model(cross_model, combined_run_id)
    for row in cross_model_summary:
        for field in SUMMARY_FIELDS:
            if isinstance(row.get(field), float):
                row[field] = round_or_nan(row[field])

    combined_dir = output_dir / "all_runs"
    write_csv(combined_dir / "cross_model_agreement.csv", cross_model, CROSS_MODEL_FIELDS)
    write_csv(combined_dir / "cross_model_summary.csv", cross_model_summary, SUMMARY_FIELDS)

    print("All selected runs calibrated for cross-model agreement:")
    print(f"  selected runs     : {len(run_ids)}")
    print(f"  cross-model rows  : {len(cross_model)}")
    print(f"  output            : {combined_dir}")


if __name__ == "__main__":
    main()
