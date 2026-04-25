import argparse
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml

from parser import parse_output


SUMMARY_FIELDS = [
    "run_id",
    "dataset",
    "model",
    "prompt",
    "n_total",
    "n_valid",
    "n_invalid",
    "parse_success_rate",
    "n_positive",
    "n_negative",
    "tp",
    "tn",
    "fp",
    "fn",
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "balanced_accuracy",
    "f1",
    "mcc",
    "auroc",
    "average_precision",
    "brier_score",
    "mean_confidence",
    "mean_prob_yes_norm",
    "n_nodes",
    "n_true_edges",
    "n_pred_edges",
    "reversed_edges",
    "shd",
]

GROUP_KEYS = ("run_id", "dataset", "model", "prompt")
DERIVED_FIELDS = [
    "prediction_binary",
    "is_valid_prediction",
    "is_correct",
    "score_yes",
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
    if value is None or not is_finite_number(value):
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
        prepared_row = dict(row)
        reparsed = parse_output(row.get("raw_output"))

        answer = row.get("answer") or reparsed["answer"]
        confidence = safe_int(row.get("confidence"))
        if confidence is None:
            confidence = reparsed["confidence"]
        reasoning = row.get("reasoning") or reparsed["reasoning"]
        parse_status = row.get("parse_status") or reparsed["parse_status"]
        if (not row.get("answer") or safe_int(row.get("confidence")) is None) and reparsed["parse_status"] == "ok":
            parse_status = "reparsed_ok"

        prepared_row["answer"] = answer
        prepared_row["confidence"] = confidence
        prepared_row["reasoning"] = reasoning
        prepared_row["parse_status"] = parse_status
        prepared_row["ground_truth"] = safe_int(row.get("ground_truth"))
        prepared_row["score_yes"] = safe_float(row.get("prob_yes_norm"))
        prediction = infer_prediction(answer)
        prepared_row["prediction_binary"] = prediction
        prepared_row["is_valid_prediction"] = prediction is not None
        prepared_row["is_correct"] = (
            prediction == prepared_row["ground_truth"]
            if prediction is not None and prepared_row["ground_truth"] in (0, 1)
            else None
        )
        prepared.append(prepared_row)
    return prepared


def mean(values):
    finite = [v for v in values if is_finite_number(v)]
    if not finite:
        return math.nan
    return sum(finite) / len(finite)


def divide(numerator, denominator):
    if denominator == 0:
        return math.nan
    return numerator / denominator


def binary_confusion(rows: list[dict]) -> dict:
    tp = tn = fp = fn = 0
    for row in rows:
        pred = row["prediction_binary"]
        truth = row["ground_truth"]
        if pred is None or truth not in (0, 1):
            continue
        if pred == 1 and truth == 1:
            tp += 1
        elif pred == 0 and truth == 0:
            tn += 1
        elif pred == 1 and truth == 0:
            fp += 1
        elif pred == 0 and truth == 1:
            fn += 1
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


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


def roc_auc_score_binary(y_true: list[int], y_score: list[float]):
    positives = sum(y_true)
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return math.nan
    ranks = rankdata(y_score)
    rank_sum_pos = sum(rank for rank, truth in zip(ranks, y_true) if truth == 1)
    return (rank_sum_pos - positives * (positives + 1) / 2.0) / (positives * negatives)


def average_precision_score_binary(y_true: list[int], y_score: list[float]):
    positives = sum(y_true)
    if positives == 0:
        return math.nan
    ranked = sorted(zip(y_score, y_true), key=lambda item: item[0], reverse=True)
    tp = 0
    fp = 0
    precision_sum = 0.0
    for _, truth in ranked:
        if truth == 1:
            tp += 1
            precision_sum += tp / (tp + fp)
        else:
            fp += 1
    return precision_sum / positives


def brier_score_binary(y_true: list[int], y_score: list[float]):
    if not y_true:
        return math.nan
    return sum((score - truth) ** 2 for truth, score in zip(y_true, y_score)) / len(y_true)


def score_metrics(rows: list[dict]) -> dict:
    score_rows = [
        row for row in rows
        if row["ground_truth"] in (0, 1) and is_finite_number(row["score_yes"])
    ]
    if not score_rows:
        return {
            "auroc": math.nan,
            "average_precision": math.nan,
            "brier_score": math.nan,
            "mean_prob_yes_norm": math.nan,
        }

    y_true = [row["ground_truth"] for row in score_rows]
    y_score = [row["score_yes"] for row in score_rows]
    return {
        "auroc": roc_auc_score_binary(y_true, y_score),
        "average_precision": average_precision_score_binary(y_true, y_score),
        "brier_score": brier_score_binary(y_true, y_score),
        "mean_prob_yes_norm": mean(y_score),
    }


def graph_metrics(rows: list[dict]) -> dict:
    true_edges = set()
    pred_edges = set()
    nodes = set()

    for row in rows:
        var_a = row.get("var_a")
        var_b = row.get("var_b")
        if not var_a or not var_b:
            continue
        nodes.add(var_a)
        nodes.add(var_b)
        edge = (var_a, var_b)
        if row["ground_truth"] == 1:
            true_edges.add(edge)
        if row["prediction_binary"] == 1:
            pred_edges.add(edge)

    reversed_edges = 0
    matched_true = set()
    matched_pred = set()

    for edge in true_edges:
        reverse = (edge[1], edge[0])
        if reverse in pred_edges and edge not in pred_edges and reverse not in true_edges:
            reversed_edges += 1
            matched_true.add(edge)
            matched_pred.add(reverse)

    remaining_true = true_edges - matched_true
    remaining_pred = pred_edges - matched_pred
    shd = len(remaining_true - remaining_pred) + len(remaining_pred - remaining_true) + 2 * reversed_edges

    return {
        "n_nodes": len(nodes),
        "n_true_edges": len(true_edges),
        "n_pred_edges": len(pred_edges),
        "reversed_edges": reversed_edges,
        "shd": shd,
    }


def summarize_group(rows: list[dict]) -> dict:
    confusion = binary_confusion(rows)
    tp = confusion["tp"]
    tn = confusion["tn"]
    fp = confusion["fp"]
    fn = confusion["fn"]
    n_valid = tp + tn + fp + fn
    n_total = len(rows)
    n_invalid = n_total - n_valid

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)
    accuracy = divide(tp + tn, n_valid)
    f1 = divide(2 * tp, 2 * tp + fp + fn)
    balanced_accuracy = mean([recall, specificity])

    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = divide((tp * tn) - (fp * fn), denom) if denom else math.nan

    score_info = score_metrics(rows)
    graph_info = graph_metrics(rows)

    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_invalid": n_invalid,
        "parse_success_rate": divide(n_valid, n_total),
        "n_positive": sum(1 for row in rows if row["ground_truth"] == 1),
        "n_negative": sum(1 for row in rows if row["ground_truth"] == 0),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "f1": f1,
        "mcc": mcc,
        "mean_confidence": mean([row["confidence"] for row in rows]),
        **score_info,
        **graph_info,
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    for field in fieldnames:
        if field not in frame.columns:
            frame[field] = pd.NA
    frame = frame[fieldnames]
    frame.to_csv(path, index=False)


def collect_base_fields(rows: list[dict]) -> list[str]:
    ordered = []
    for row in rows:
        for field in row.keys():
            if field not in ordered and field != "_source_file" and field not in DERIVED_FIELDS:
                ordered.append(field)
    return ordered


def build_evaluated_rows(rows: list[dict]) -> list[dict]:
    evaluated = []
    for row in rows:
        enriched = dict(row)
        enriched["prediction_binary"] = row["prediction_binary"]
        enriched["is_valid_prediction"] = row["is_valid_prediction"]
        enriched["is_correct"] = row["is_correct"]
        enriched["score_yes"] = row["score_yes"]
        evaluated.append(enriched)
    return evaluated


def select_run_ids(config: dict, cli_run_ids: list[str] | None) -> list[str]:
    if cli_run_ids:
        return cli_run_ids
    evaluation_cfg = config.get("evaluation", {})
    run_ids = evaluation_cfg.get("run_ids", [])
    if run_ids:
        return [str(run_id) for run_id in run_ids]
    results_dir = Path(config.get("output_dir", "results/"))
    discovered = sorted(
        path.name.removeprefix("run_")
        for path in results_dir.glob("run_*")
        if path.is_dir()
    )
    return discovered


def write_run_outputs(output_root: Path, run_id: str, rows: list[dict], summary_rows: list[dict]):
    run_root = output_root / f"run_{run_id}"
    write_csv(run_root / "evaluation_summary.csv", summary_rows, SUMMARY_FIELDS)

    base_fields = collect_base_fields(rows)
    output_fields = ["_source_file"] + base_fields + DERIVED_FIELDS

    grouped_rows = defaultdict(list)
    for row in rows:
        grouped_rows[(row["dataset"], row["model"], row["prompt"])].append(row)

    for (dataset, model, prompt), prompt_rows in sorted(grouped_rows.items()):
        prompt_dir = run_root / dataset / model
        evaluated_path = prompt_dir / f"{prompt}_evaluated.csv"
        summary_path = prompt_dir / f"{prompt}_summary.csv"
        write_csv(evaluated_path, build_evaluated_rows(prompt_rows), output_fields)

        prompt_summary = [
            next(
                summary for summary in summary_rows
                if summary["dataset"] == dataset and summary["model"] == model and summary["prompt"] == prompt
            )
        ]
        write_csv(summary_path, prompt_summary, SUMMARY_FIELDS)


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved causal discovery result CSVs.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--run-id",
        action="append",
        dest="run_ids",
        help="Specific run_id to evaluate. Pass multiple times for multiple runs.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    results_dir = Path(config.get("output_dir", "results/"))
    evaluation_cfg = config.get("evaluation", {})
    evaluated_output_dir = Path(evaluation_cfg.get("output_dir", "results/evaluated_results"))
    run_ids = select_run_ids(config, args.run_ids)

    if not run_ids:
        raise SystemExit("No run IDs selected for evaluation.")

    total_rows = 0
    total_groups = 0

    for run_id in run_ids:
        raw_rows = load_run_rows(results_dir, run_id)
        rows = prepare_rows(raw_rows)

        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row.get(name, "") for name in GROUP_KEYS)].append(row)

        summary_rows = []
        for key in sorted(groups):
            grouped_rows = groups[key]
            summary = summarize_group(grouped_rows)
            for name, value in zip(GROUP_KEYS, key):
                summary[name] = value
            for field in SUMMARY_FIELDS:
                if field in summary and isinstance(summary[field], float):
                    summary[field] = round_or_nan(summary[field])
            summary_rows.append(summary)

        write_run_outputs(evaluated_output_dir, run_id, rows, summary_rows)

        total_rows += len(rows)
        total_groups += len(summary_rows)
        print(f"Run {run_id}        : {len(rows)} rows, {len(summary_rows)} groups")
        print(f"Evaluated outputs   : {evaluated_output_dir / f'run_{run_id}'}")

    print(f"Total rows evaluated : {total_rows}")
    print(f"Total groups         : {total_groups}")


if __name__ == "__main__":
    main()
