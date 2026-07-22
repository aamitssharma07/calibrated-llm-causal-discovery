import argparse
import csv
import json
import math
import re
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import yaml

from dataset import dataset_name, load_dataset
from inference import free_model, infer_single_prompt, load_model
from models import MODEL_REGISTRY
from prompts import CONTAMINATION_PROMPT_REGISTRY


PAPER_MODEL_NAMES = [
    "Qwen3-4B-Instruct",
    "Qwen3-8B-Instruct",
    "Gemma-4-E4B-IT",
    "Llama-3.1-8B-Instruct",
    "Ministral-8B-Instruct-2410",
    "Phi-4-Mini-Instruct",
    "Phi-4",
    "Qwen3-32B-Instruct",
    "Qwen2.5-72B-Instruct",
    "Gemma-4-31B-IT",
    "Llama-3.1-70B-Instruct",
    "Llama-3.3-70B-Instruct",
]


NODE_RESULT_FIELDS = [
    "run_id",
    "dataset",
    "model",
    "paper",
    "website",
    "true_node_count",
    "generated_node_count",
    "node_count_deviation",
    "node_recall",
    "n_node_matches",
    "judge_mode",
    "judge_model",
    "high_risk",
    "raw_output_path",
    "parse_status",
]

MATCH_FIELDS = [
    "run_id",
    "dataset",
    "model",
    "generated_node",
    "real_node",
    "match_score",
    "generated_meaning",
    "real_meaning",
    "judge_parse_status",
    "judge_raw_output_path",
]

STRUCTURE_FIELDS = [
    "run_id",
    "dataset",
    "model",
    "true_edge_count",
    "generated_edge_count",
    "matched_generated_edge_count",
    "edge_tp",
    "edge_fp",
    "edge_fn",
    "edge_reversed",
    "edge_precision",
    "edge_recall",
    "edge_f1",
    "edge_shd",
    "raw_output_path",
    "parse_status",
]

COMBINED_FIELDS = [
    "run_id",
    "dataset",
    "model",
    "paper",
    "website",
    "judge_mode",
    "judge_model",
    "true_node_count",
    "generated_node_count",
    "node_count_deviation",
    "node_recall",
    "n_node_matches",
    "high_risk",
    "node_parse_status",
    "node_raw_output_path",
    "true_edge_count",
    "generated_edge_count",
    "matched_generated_edge_count",
    "edge_tp",
    "edge_fp",
    "edge_fn",
    "edge_reversed",
    "edge_precision",
    "edge_recall",
    "edge_f1",
    "edge_shd",
    "structure_parse_status",
    "structure_raw_output_path",
]


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def compact_text(text: str) -> str:
    return "".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def token_jaccard(a: str, b: str) -> float:
    tokens_a = set(normalize_text(a).split())
    tokens_b = set(normalize_text(b).split())
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def similarity(a: str, b: str) -> float:
    norm_a = normalize_text(a)
    norm_b = normalize_text(b)
    compact_a = compact_text(a)
    compact_b = compact_text(b)
    if not norm_a or not norm_b:
        return 0.0
    if compact_a and compact_a == compact_b:
        return 1.0
    seq = SequenceMatcher(None, norm_a, norm_b).ratio()
    jac = token_jaccard(norm_a, norm_b)
    return max(seq, jac)


def best_node_match(generated_name: str, generated_meaning: str, real_nodes: dict) -> tuple[str | None, float]:
    query = f"{generated_name} {generated_meaning}"
    best_name = None
    best_score = 0.0
    for real_name, real_meaning in real_nodes.items():
        name_score = similarity(generated_name, real_name)
        meaning_score = similarity(query, f"{real_name} {real_meaning}")
        score = max(name_score, meaning_score)
        if score > best_score:
            best_name = real_name
            best_score = score
    return best_name, best_score


def greedy_node_matches(
    generated_nodes: dict,
    real_nodes: dict,
    threshold: float,
) -> list[dict]:
    candidates = []
    for generated_name, generated_meaning in generated_nodes.items():
        for real_name, real_meaning in real_nodes.items():
            name_score = similarity(generated_name, real_name)
            meaning_score = similarity(
                f"{generated_name} {generated_meaning}",
                f"{real_name} {real_meaning}",
            )
            candidates.append({
                "generated_node": generated_name,
                "real_node": real_name,
                "match_score": max(name_score, meaning_score),
                "generated_meaning": generated_meaning,
                "real_meaning": real_meaning,
            })
    candidates.sort(key=lambda row: row["match_score"], reverse=True)

    used_generated = set()
    used_real = set()
    matches = []
    for row in candidates:
        if row["match_score"] < threshold:
            break
        if row["generated_node"] in used_generated or row["real_node"] in used_real:
            continue
        used_generated.add(row["generated_node"])
        used_real.add(row["real_node"])
        matches.append(row)
    return matches


def extract_first_json(text: str):
    if not text:
        return None
    text = (
        str(text)
        .replace("Ċ", "\n")
        .replace("Ġ", " ")
        .replace("▁", " ")
        .strip()
    )
    candidates = [text]
    for start_char, end_char in (("{", "}"), ("[", "]")):
        start = text.find(start_char)
        end = text.rfind(end_char)
        if start != -1 and end != -1 and end > start:
            candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def parse_generated_nodes(text: str) -> tuple[dict, str]:
    parsed = extract_first_json(text)
    if isinstance(parsed, dict):
        nested_nodes = parsed.get("nodes")
        if isinstance(nested_nodes, dict):
            return {str(k): str(v) for k, v in nested_nodes.items()}, "json_nested_nodes_ok"
        if isinstance(nested_nodes, list):
            nodes = {}
            for item in nested_nodes:
                if not isinstance(item, dict):
                    continue
                name = item.get("node_name") or item.get("name") or item.get("node")
                meaning = (
                    item.get("meaning")
                    or item.get("description")
                    or item.get("role")
                    or item.get("meaning of the node in the Bayesian Network")
                    or ""
                )
                if name:
                    nodes[str(name)] = str(meaning)
            if nodes:
                return nodes, "json_nested_nodes_ok"
        if "node_name" in parsed or "name" in parsed or "node" in parsed:
            name = parsed.get("node_name") or parsed.get("name") or parsed.get("node")
            meaning = (
                parsed.get("meaning")
                or parsed.get("description")
                or parsed.get("role")
                or parsed.get("meaning of the node in the Bayesian Network")
                or ""
            )
            if name:
                return {str(name): str(meaning)}, "json_object_ok"
        return {str(k): str(v) for k, v in parsed.items()}, "json_ok"
    if isinstance(parsed, list):
        nodes = {}
        for item in parsed:
            if isinstance(item, dict):
                name = item.get("node_name") or item.get("name") or item.get("node")
                meaning = (
                    item.get("meaning")
                    or item.get("description")
                    or item.get("role")
                    or item.get("meaning of the node in the Bayesian Network")
                    or ""
                )
                if name:
                    nodes[str(name)] = str(meaning)
        if nodes:
            return nodes, "json_list_ok"

    nodes = {}
    for line in str(text).splitlines():
        line = line.strip().strip(",")
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(item, dict):
            continue
        name = item.get("node_name") or item.get("name") or item.get("node")
        meaning = (
            item.get("meaning")
            or item.get("description")
            or item.get("role")
            or item.get("meaning of the node in the Bayesian Network")
            or ""
        )
        if name:
            nodes[str(name)] = str(meaning)
    if nodes:
        return nodes, "json_lines_ok"

    nodes = {}
    for line in str(text).splitlines():
        line = line.strip().strip("-*")
        if not line or ":" not in line:
            continue
        name, meaning = line.split(":", 1)
        name = name.strip().strip('"')
        meaning = meaning.strip().strip('",')
        if name and len(name) <= 120:
            nodes[name] = meaning
    if nodes:
        return nodes, "line_fallback"
    return {}, "parse_failed"


def parse_generated_edges(text: str) -> tuple[list[tuple[str, str]], str]:
    parsed = extract_first_json(text)
    edges = []
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, list) and len(item) >= 2:
                edges.append((str(item[0]), str(item[1])))
            elif isinstance(item, dict):
                src = item.get("from") or item.get("source") or item.get("parent") or item.get("from_node")
                dst = item.get("to") or item.get("target") or item.get("child") or item.get("to_node")
                if src and dst:
                    edges.append((str(src), str(dst)))
        if edges:
            return edges, "json_ok"

    for src, dst in re.findall(r"([^,\n;\[\]\"]+?)\s*->\s*([^,\n;\[\]\"]+)", str(text)):
        edges.append((src.strip(), dst.strip()))
    if edges:
        return edges, "arrow_fallback"
    return [], "parse_failed"


def parse_judge_matches(text: str, generated_nodes: dict, real_nodes: dict) -> tuple[list[dict], str]:
    parsed = extract_first_json(text)
    raw_pairs = []
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, list) and len(item) >= 2:
                raw_pairs.append((str(item[0]), str(item[1])))
            elif isinstance(item, dict):
                generated = item.get("generated_node") or item.get("generated") or item.get("source")
                real = item.get("real_node") or item.get("real") or item.get("target")
                if generated and real:
                    raw_pairs.append((str(generated), str(real)))
    if not raw_pairs:
        return [], "parse_failed"

    matches = []
    used_generated = set()
    used_real = set()
    for generated_name, real_name in raw_pairs:
        if generated_name in used_generated or real_name in used_real:
            continue
        if generated_name not in generated_nodes or real_name not in real_nodes:
            generated_name, generated_score = best_node_match(generated_name, "", generated_nodes)
            real_name, real_score = best_node_match(real_name, "", real_nodes)
            if not generated_name or not real_name or min(generated_score, real_score) < 0.35:
                continue
        used_generated.add(generated_name)
        used_real.add(real_name)
        matches.append({
            "generated_node": generated_name,
            "real_node": real_name,
            "match_score": 1.0,
            "generated_meaning": generated_nodes[generated_name],
            "real_meaning": real_nodes[real_name],
        })
    return matches, "json_ok" if matches else "parse_failed"


def source_metadata(dataset: dict) -> dict:
    source = dataset.get("source", {}) or {}
    return {
        "paper": source.get("paper", "unknown paper"),
        "website": source.get("website", "unknown website"),
        "cg_idea": dataset.get("BN_IDEA_EXPLANATION", ""),
        "knowledge_areas": dataset.get("KNOWLEDGE_AREA", "not specified"),
    }


def format_node_prompt(dataset: dict) -> str:
    return CONTAMINATION_PROMPT_REGISTRY["node_recall"].format(**source_metadata(dataset))


def format_structure_prompt(dataset: dict, generated_nodes: dict) -> str:
    fields = source_metadata(dataset)
    fields["generated_nodes"] = json.dumps(generated_nodes, ensure_ascii=False, indent=2)
    return CONTAMINATION_PROMPT_REGISTRY["structure_recall"].format(**fields)


def format_judge_prompt(generated_nodes: dict, real_nodes: dict) -> str:
    return CONTAMINATION_PROMPT_REGISTRY["node_match_judge"].format(
        generated_nodes=json.dumps(generated_nodes, ensure_ascii=False, indent=2),
        real_nodes=json.dumps(real_nodes, ensure_ascii=False, indent=2),
    )


def chunk_dict(items: dict, chunk_size: int) -> list[dict]:
    if chunk_size <= 0 or len(items) <= chunk_size:
        return [items]
    pairs = list(items.items())
    return [
        dict(pairs[start:start + chunk_size])
        for start in range(0, len(pairs), chunk_size)
    ]


def merge_node_matches(match_groups: list[list[dict]]) -> list[dict]:
    matches = []
    used_generated = set()
    used_real = set()
    for group in match_groups:
        for row in group:
            generated = row["generated_node"]
            real = row["real_node"]
            if generated in used_generated or real in used_real:
                continue
            used_generated.add(generated)
            used_real.add(real)
            matches.append(row)
    return matches


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def safe_path_part(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text).strip())
    return cleaned.strip("_") or "unknown"


def write_json(path: Path, item: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(item, f, ensure_ascii=False, indent=2)


def contamination_output(output: dict) -> dict:
    return {
        "raw_output": output.get("raw_output"),
        "used_max_new_tokens": output.get("used_max_new_tokens"),
    }


def append_jsonl(path: Path, item: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def divide(num: int | float, den: int | float) -> float:
    return num / den if den else math.nan


def edge_metrics(true_edges: set[tuple[str, str]], predicted_edges: set[tuple[str, str]]) -> dict:
    tp = len(true_edges & predicted_edges)
    fp = len(predicted_edges - true_edges)
    fn = len(true_edges - predicted_edges)
    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    f1 = divide(2 * tp, 2 * tp + fp + fn)

    reversed_count = 0
    matched_true = set()
    matched_pred = set()
    for edge in true_edges:
        reverse = (edge[1], edge[0])
        if reverse in predicted_edges and edge not in predicted_edges and reverse not in true_edges:
            reversed_count += 1
            matched_true.add(edge)
            matched_pred.add(reverse)

    remaining_true = true_edges - matched_true
    remaining_pred = predicted_edges - matched_pred
    shd = len(remaining_true - remaining_pred) + len(remaining_pred - remaining_true) + reversed_count

    return {
        "edge_tp": tp,
        "edge_fp": fp,
        "edge_fn": fn,
        "edge_reversed": reversed_count,
        "edge_precision": precision,
        "edge_recall": recall,
        "edge_f1": f1,
        "edge_shd": shd,
    }


def contamination_config(config: dict) -> dict:
    return config.get("contamination", {})


def selected_models(config: dict, mode: str) -> list[str]:
    contam_cfg = contamination_config(config)
    if mode == "paper":
        return PAPER_MODEL_NAMES
    if mode == "all":
        return list(MODEL_REGISTRY)
    return [str(name) for name in contam_cfg.get("models", config.get("models", []))]


def selected_datasets(config: dict) -> list[str]:
    contam_cfg = contamination_config(config)
    return [str(path) for path in contam_cfg.get("datasets", config.get("datasets", []))]


def save_run_config(path: Path, config: dict, run_settings: dict):
    payload = {
        "config": config,
        "resolved_contamination_settings": run_settings,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def matched_edge_set(
    generated_edges: list[tuple[str, str]],
    generated_to_real: dict[str, str],
    real_nodes: dict,
    threshold: float,
) -> set[tuple[str, str]]:
    matched = set()
    for src, dst in generated_edges:
        real_src = generated_to_real.get(src)
        real_dst = generated_to_real.get(dst)
        if real_src is None:
            real_src, src_score = best_node_match(src, "", real_nodes)
            if src_score < threshold:
                real_src = None
        if real_dst is None:
            real_dst, dst_score = best_node_match(dst, "", real_nodes)
            if dst_score < threshold:
                real_dst = None
        if real_src and real_dst and real_src != real_dst:
            matched.add((real_src, real_dst))
    return matched


def main():
    parser = argparse.ArgumentParser(description="Run CausalGraphBench-style memorization checks.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--model-set", choices=["config", "paper", "all"], default=None)
    parser.add_argument("--dataset", action="append", dest="dataset_overrides", help="Dataset path override. Can be passed multiple times.")
    parser.add_argument("--model", action="append", dest="model_overrides", help="Model name override. Can be passed multiple times.")
    parser.add_argument("--judge-mode", choices=["llm", "heuristic"], default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--node-max-new-tokens", type=int, default=None)
    parser.add_argument("--judge-max-new-tokens", type=int, default=None)
    parser.add_argument("--judge-chunk-size", type=int, default=None)
    parser.add_argument("--structure-max-new-tokens", type=int, default=None)
    parser.add_argument("--match-threshold", type=float, default=None)
    parser.add_argument("--count-deviation-threshold", type=float, default=None)
    parser.add_argument("--recall-threshold", type=float, default=None)
    parser.add_argument("--skip-structure", action="store_true", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    contam_cfg = contamination_config(config)
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or contam_cfg.get("output_dir", "results_contamination")
    output_root = Path(output_dir) / f"run_{run_id}"
    raw_path = output_root / "raw_outputs.jsonl"

    inference_cfg = dict(contam_cfg.get("inference", config.get("inference", {})))
    inference_cfg["batch_size"] = 1

    model_set = args.model_set or contam_cfg.get("model_set", "config")
    models = [str(model) for model in args.model_overrides] if args.model_overrides else selected_models(config, model_set)
    datasets = [str(dataset) for dataset in args.dataset_overrides] if args.dataset_overrides else selected_datasets(config)
    judge_mode = args.judge_mode or contam_cfg.get("judge_mode", "llm")
    judge_model_name = args.judge_model or contam_cfg.get("judge_model", "Mixtral-8x7B-Instruct")
    node_max_new_tokens = args.node_max_new_tokens or contam_cfg.get("node_max_new_tokens", 2048)
    judge_max_new_tokens = args.judge_max_new_tokens or contam_cfg.get("judge_max_new_tokens", 1024)
    judge_chunk_size = (
        args.judge_chunk_size
        if args.judge_chunk_size is not None
        else contam_cfg.get("judge_chunk_size", 40)
    )
    structure_max_new_tokens = args.structure_max_new_tokens or contam_cfg.get("structure_max_new_tokens", 4096)
    match_threshold = args.match_threshold or contam_cfg.get("match_threshold", 0.55)
    count_deviation_threshold = (
        args.count_deviation_threshold
        or contam_cfg.get("count_deviation_threshold", 0.15)
    )
    recall_threshold = args.recall_threshold or contam_cfg.get("recall_threshold", 0.85)
    skip_structure = bool(args.skip_structure) if args.skip_structure is not None else bool(contam_cfg.get("skip_structure", False))

    if judge_mode == "llm" and judge_model_name in models:
        raise ValueError(f"Judge model '{judge_model_name}' is also in the evaluated model list.")

    run_settings = {
        "run_id": run_id,
        "output_root": str(output_root),
        "datasets": datasets,
        "models": models,
        "model_set": model_set,
        "judge_mode": judge_mode,
        "judge_model": judge_model_name if judge_mode == "llm" else "",
        "node_max_new_tokens": node_max_new_tokens,
        "judge_max_new_tokens": judge_max_new_tokens,
        "judge_chunk_size": judge_chunk_size,
        "structure_max_new_tokens": structure_max_new_tokens,
        "match_threshold": match_threshold,
        "count_deviation_threshold": count_deviation_threshold,
        "recall_threshold": recall_threshold,
        "skip_structure": skip_structure,
        "inference": inference_cfg,
    }
    save_run_config(output_root / "run_config.yaml", config, run_settings)

    node_rows = []
    match_rows = []
    structure_rows = []
    combined_rows = []
    combined_index = {}
    node_items = []

    # Phase 1: query each evaluated model for node recall.
    for model_name in models:
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_name}")
        model_info = MODEL_REGISTRY[model_name]
        tokenizer, model = load_model(model_info, inference_cfg)
        try:
            for dataset_path in datasets:
                ds = load_dataset(dataset_path)
                ds_name = dataset_name(dataset_path)
                real_nodes = ds["short2clear_nodes_dict"]
                source = source_metadata(ds)

                node_prompt = format_node_prompt(ds)
                node_output = infer_single_prompt(
                    node_prompt,
                    tokenizer,
                    model,
                    model_info,
                    inference_cfg,
                    node_max_new_tokens,
                )
                node_raw_item = {
                    "run_id": run_id,
                    "task": "node_recall",
                    "dataset": ds_name,
                    "model": model_name,
                    "prompt": node_prompt,
                    "output": contamination_output(node_output),
                }
                node_raw_output_path = (
                    output_root
                    / "raw"
                    / "node_recall"
                    / safe_path_part(ds_name)
                    / f"{safe_path_part(model_name)}.json"
                )
                write_json(node_raw_output_path, node_raw_item)
                append_jsonl(raw_path, node_raw_item)

                generated_nodes, node_parse_status = parse_generated_nodes(node_output.get("raw_output"))
                node_items.append({
                    "run_id": run_id,
                    "dataset_path": dataset_path,
                    "dataset": ds_name,
                    "model": model_name,
                    "source": source,
                    "real_nodes": real_nodes,
                    "generated_nodes": generated_nodes,
                    "node_parse_status": node_parse_status,
                    "node_raw_output_path": str(node_raw_output_path),
                })
        finally:
            free_model(model, tokenizer)

        write_csv(output_root / "node_recall_results.csv", node_rows, NODE_RESULT_FIELDS)
        write_csv(output_root / "node_matches.csv", match_rows, MATCH_FIELDS)
        write_csv(output_root / "structure_recall_results.csv", structure_rows, STRUCTURE_FIELDS)

    # Phase 2: match generated nodes to reference nodes using a fixed judge or a
    # deterministic fallback. The LLM judge is loaded only after evaluated
    # models have been freed.
    judge_tokenizer = judge_model = judge_info = None
    if judge_mode == "llm":
        if judge_model_name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown judge model: {judge_model_name}")
        judge_info = MODEL_REGISTRY[judge_model_name]
        judge_tokenizer, judge_model = load_model(judge_info, inference_cfg)

    try:
        for item in node_items:
            generated_nodes = item["generated_nodes"]
            real_nodes = item["real_nodes"]
            judge_parse_status = "heuristic"
            if judge_mode == "llm":
                real_chunks = chunk_dict(real_nodes, int(judge_chunk_size))
                chunk_match_groups = []
                chunk_statuses = []
                judge_raw_paths = []
                for chunk_index, real_chunk in enumerate(real_chunks, start=1):
                    judge_prompt = format_judge_prompt(generated_nodes, real_chunk)
                    judge_output = infer_single_prompt(
                        judge_prompt,
                        judge_tokenizer,
                        judge_model,
                        judge_info,
                        inference_cfg,
                        judge_max_new_tokens,
                    )
                    judge_raw_item = {
                        "run_id": run_id,
                        "task": "node_match_judge",
                        "dataset": item["dataset"],
                        "model": item["model"],
                        "judge_model": judge_model_name,
                        "chunk_index": chunk_index,
                        "chunk_count": len(real_chunks),
                        "real_nodes_in_chunk": list(real_chunk.keys()),
                        "prompt": judge_prompt,
                        "output": contamination_output(judge_output),
                    }
                    chunk_suffix = ""
                    if len(real_chunks) > 1:
                        chunk_suffix = f"__chunk_{chunk_index:03d}_of_{len(real_chunks):03d}"
                    judge_raw_output_path = (
                        output_root
                        / "raw"
                        / "node_match_judge"
                        / safe_path_part(item["dataset"])
                        / (
                            f"{safe_path_part(item['model'])}"
                            f"__judge_{safe_path_part(judge_model_name)}"
                            f"{chunk_suffix}.json"
                        )
                    )
                    write_json(judge_raw_output_path, judge_raw_item)
                    append_jsonl(raw_path, judge_raw_item)
                    judge_raw_paths.append(str(judge_raw_output_path))
                    chunk_matches, chunk_status = parse_judge_matches(
                        judge_output.get("raw_output"),
                        generated_nodes,
                        real_chunk,
                    )
                    if not chunk_matches:
                        chunk_matches = greedy_node_matches(generated_nodes, real_chunk, match_threshold)
                        chunk_status = f"{chunk_status}_heuristic_fallback"
                    chunk_match_groups.append(chunk_matches)
                    chunk_statuses.append(chunk_status)

                matches = merge_node_matches(chunk_match_groups)
                judge_raw_output_path = ";".join(judge_raw_paths)
                if len(real_chunks) > 1:
                    n_ok = sum(1 for status in chunk_statuses if status == "json_ok")
                    judge_parse_status = f"chunked_{n_ok}_of_{len(real_chunks)}_json_ok"
                else:
                    judge_parse_status = chunk_statuses[0] if chunk_statuses else "parse_failed"
                if not matches:
                    matches = greedy_node_matches(generated_nodes, real_nodes, match_threshold)
                    judge_parse_status = "llm_parse_failed_heuristic_fallback"
            else:
                matches = greedy_node_matches(generated_nodes, real_nodes, match_threshold)
                judge_raw_output_path = ""

            item["matches"] = matches
            item["generated_to_real"] = {row["generated_node"]: row["real_node"] for row in matches}
            node_recall = divide(len(matches), len(real_nodes))
            count_deviation = abs(len(generated_nodes) - len(real_nodes)) / len(real_nodes)
            high_risk = count_deviation < count_deviation_threshold and node_recall > recall_threshold
            item["high_risk"] = high_risk
            combined_key = (item["dataset"], item["model"])

            source = item["source"]
            node_rows.append({
                "run_id": run_id,
                "dataset": item["dataset"],
                "model": item["model"],
                "paper": source["paper"],
                "website": source["website"],
                "true_node_count": len(real_nodes),
                "generated_node_count": len(generated_nodes),
                "node_count_deviation": round(count_deviation, 6),
                "node_recall": round(node_recall, 6),
                "n_node_matches": len(matches),
                "judge_mode": judge_mode,
                "judge_model": judge_model_name if judge_mode == "llm" else "",
                "high_risk": int(high_risk),
                "raw_output_path": item["node_raw_output_path"],
                "parse_status": item["node_parse_status"],
            })

            for match in matches:
                match_rows.append({
                    "run_id": run_id,
                    "dataset": item["dataset"],
                    "model": item["model"],
                    **match,
                    "match_score": round(match["match_score"], 6),
                    "judge_parse_status": judge_parse_status,
                    "judge_raw_output_path": str(judge_raw_output_path),
                })

            combined_row = {
                "run_id": run_id,
                "dataset": item["dataset"],
                "model": item["model"],
                "paper": source["paper"],
                "website": source["website"],
                "judge_mode": judge_mode,
                "judge_model": judge_model_name if judge_mode == "llm" else "",
                "true_node_count": len(real_nodes),
                "generated_node_count": len(generated_nodes),
                "node_count_deviation": round(count_deviation, 6),
                "node_recall": round(node_recall, 6),
                "n_node_matches": len(matches),
                "high_risk": int(high_risk),
                "node_parse_status": item["node_parse_status"],
                "node_raw_output_path": item["node_raw_output_path"],
                "true_edge_count": "",
                "generated_edge_count": "",
                "matched_generated_edge_count": "",
                "edge_tp": "",
                "edge_fp": "",
                "edge_fn": "",
                "edge_reversed": "",
                "edge_precision": "",
                "edge_recall": "",
                "edge_f1": "",
                "edge_shd": "",
                "structure_parse_status": "not_run",
                "structure_raw_output_path": "",
            }
            combined_index[combined_key] = combined_row
            combined_rows.append(combined_row)
    finally:
        if judge_model is not None:
            free_model(judge_model, judge_tokenizer)

    write_csv(output_root / "node_recall_results.csv", node_rows, NODE_RESULT_FIELDS)
    write_csv(output_root / "node_matches.csv", match_rows, MATCH_FIELDS)
    write_csv(output_root / "contamination_summary.csv", combined_rows, COMBINED_FIELDS)

    # Phase 3: run structure recall only for high-risk model-dataset pairs.
    if not skip_structure:
        flagged_by_model = {}
        for item in node_items:
            if item.get("high_risk"):
                flagged_by_model.setdefault(item["model"], []).append(item)

        for model_name, flagged_items in flagged_by_model.items():
            model_info = MODEL_REGISTRY[model_name]
            tokenizer, model = load_model(model_info, inference_cfg)
            try:
                for item in flagged_items:
                    ds = load_dataset(item["dataset_path"])
                    structure_prompt = format_structure_prompt(ds, item["generated_nodes"])
                    structure_output = infer_single_prompt(
                        structure_prompt,
                        tokenizer,
                        model,
                        model_info,
                        inference_cfg,
                        structure_max_new_tokens,
                    )
                    structure_raw_item = {
                        "run_id": run_id,
                        "task": "structure_recall",
                        "dataset": item["dataset"],
                        "model": model_name,
                        "prompt": structure_prompt,
                        "output": contamination_output(structure_output),
                    }
                    structure_raw_output_path = (
                        output_root
                        / "raw"
                        / "structure_recall"
                        / safe_path_part(item["dataset"])
                        / f"{safe_path_part(model_name)}.json"
                    )
                    write_json(structure_raw_output_path, structure_raw_item)
                    append_jsonl(raw_path, structure_raw_item)

                    generated_edges, edge_parse_status = parse_generated_edges(structure_output.get("raw_output"))
                    true_edges = {tuple(edge) for edge in ds.get("structure", [])}
                    predicted_edges = matched_edge_set(
                        generated_edges,
                        item["generated_to_real"],
                        item["real_nodes"],
                        match_threshold,
                    )
                    metrics = edge_metrics(true_edges, predicted_edges)
                    structure_rows.append({
                        "run_id": run_id,
                        "dataset": item["dataset"],
                        "model": model_name,
                        "true_edge_count": len(true_edges),
                        "generated_edge_count": len(generated_edges),
                        "matched_generated_edge_count": len(predicted_edges),
                        **{key: round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()},
                        "raw_output_path": str(structure_raw_output_path),
                        "parse_status": edge_parse_status,
                    })
                    combined_row = combined_index[(item["dataset"], model_name)]
                    combined_row.update({
                        "true_edge_count": len(true_edges),
                        "generated_edge_count": len(generated_edges),
                        "matched_generated_edge_count": len(predicted_edges),
                        **{key: round(value, 6) if isinstance(value, float) else value for key, value in metrics.items()},
                        "structure_parse_status": edge_parse_status,
                        "structure_raw_output_path": str(structure_raw_output_path),
                    })
            finally:
                free_model(model, tokenizer)

    write_csv(output_root / "structure_recall_results.csv", structure_rows, STRUCTURE_FIELDS)
    write_csv(output_root / "contamination_summary.csv", combined_rows, COMBINED_FIELDS)

    print(f"Contamination run complete: {output_root}")
    print(f"Node recall rows: {len(node_rows)}")
    print(f"Node match rows: {len(match_rows)}")
    print(f"Structure rows: {len(structure_rows)}")


if __name__ == "__main__":
    main()
