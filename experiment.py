# experiment.py
# Orchestrates the full experiment: load config → datasets → models → prompts → inference → save.
# All heavy logic lives in the module files; this file only coordinates.
# Errors at every level are caught, logged, and stored in results — the script never stops mid-run.

import yaml
import traceback
from datetime import datetime

from models   import MODEL_REGISTRY
from prompts  import PROMPT_REGISTRY
from dataset  import load_dataset, get_all_pairs, dataset_name
from inference import load_model, batched_inference, free_model, infer_single_prompt
from parser   import parse_output
from output   import (
    make_run_dir, save_config_snapshot,
    get_run_csv_path, init_run_csv,
    append_rows, append_to_master,
    build_cfg_columns,
)

NAN = float("nan")


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def format_prompt(template: str, pair: dict) -> str:
    return template.format(
        var_a=pair["var_a"],
        def_a=pair["def_a"],
        var_b=pair["var_b"],
        def_b=pair["def_b"],
        context=pair["context"],
    )


def validate_config(config: dict):
    for p in config.get("prompts", []):
        assert p in PROMPT_REGISTRY, f"Unknown prompt '{p}' in config.yaml"
    for m in config.get("models", []):
        assert m in MODEL_REGISTRY, f"Unknown model '{m}' in config.yaml"
    for model_name in config.get("model_overrides", {}):
        assert model_name in MODEL_REGISTRY, f"Unknown model override '{model_name}' in config.yaml"


def get_max_new_tokens(config: dict, model_name: str, prompt_name: str) -> int:
    model_overrides = config.get("model_overrides", {})
    model_cfg = model_overrides.get(model_name, {})
    model_prompt_max = model_cfg.get("prompt_max_tokens", {})
    if prompt_name in model_prompt_max:
        return model_prompt_max[prompt_name]
    return config.get("prompt_max_tokens", {}).get(prompt_name, 64)


def get_retry_max_new_tokens(config: dict, base_max_new_tokens: int) -> int:
    retry_cfg = config.get("parse_retry", {})
    multiplier = retry_cfg.get("max_new_tokens_multiplier", 2)
    max_cap = retry_cfg.get("max_new_tokens_cap", 1024)
    return min(max_cap, max(base_max_new_tokens + 1, int(base_max_new_tokens * multiplier)))


def should_retry_parse(parsed: dict) -> bool:
    return parsed.get("parse_status") in {
        "missing_answer_confidence",
        "missing_answer",
        "missing_confidence",
    }


def build_output_row(output: dict, parsed: dict) -> dict:
    return {
        "answer":        parsed["answer"],
        "confidence":    parsed["confidence"],
        "reasoning":     parsed["reasoning"],
        "parse_status":  parsed["parse_status"],
        "raw_output":    output["raw_output"],
        "logit_yes":     output["logit_yes"],
        "logit_no":      output["logit_no"],
        "prob_yes_raw":  output["prob_yes_raw"],
        "prob_no_raw":   output["prob_no_raw"],
        "prob_yes_norm": output["prob_yes_norm"],
        "prob_no_norm":  output["prob_no_norm"],
        "cfg_max_new_tokens": output.get("used_max_new_tokens"),
        "error":         None,
    }


def empty_output(error_msg: str) -> dict:
    """Return a result dict with all output fields null and the error recorded."""
    return {
        "answer":        None,
        "confidence":    None,
        "reasoning":     None,
        "parse_status":  "not_parsed",
        "raw_output":    None,
        "logit_yes":     NAN,
        "logit_no":      NAN,
        "prob_yes_raw":  NAN,
        "prob_no_raw":   NAN,
        "prob_yes_norm": NAN,
        "prob_no_norm":  NAN,
        "error":         error_msg,
    }


def run_experiment(config_path: str = "config.yaml"):
    config        = load_config(config_path)
    validate_config(config)

    dataset_paths     = config["datasets"]
    prompt_names      = config["prompts"]
    model_names       = config["models"]
    inference_cfg     = config.get("inference", {})
    output_dir        = config.get("output_dir", "results/")

    run_id   = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir  = make_run_dir(output_dir, run_id)

    save_config_snapshot(run_dir, config_path)

    print(f"Run ID   : {run_id}")
    print(f"Datasets : {len(dataset_paths)}")
    print(f"Prompts  : {prompt_names}")
    print(f"Models   : {model_names}")
    print(f"Inference: {inference_cfg}")
    print("-" * 60)

    for dataset_path in dataset_paths:

        # --- Dataset loading ---
        try:
            ds      = load_dataset(dataset_path)
            ds_name = dataset_name(dataset_path)
            pairs   = get_all_pairs(ds)
            print(f"\nDataset: {ds_name} | {len(pairs)} pairs")
        except Exception as e:
            print(f"[ERROR] Failed to load dataset {dataset_path}: {e}")
            continue

        for model_name in model_names:

            # --- Model loading ---
            try:
                model_info       = MODEL_REGISTRY[model_name]
                tokenizer, model = load_model(model_info, inference_cfg)
            except Exception as e:
                print(f"[ERROR] Failed to load model {model_name}: {e}")
                print(traceback.format_exc())
                continue

            for prompt_name in prompt_names:
                template       = PROMPT_REGISTRY[prompt_name]
                run_csv        = get_run_csv_path(run_dir, ds_name, model_name, prompt_name)
                init_run_csv(run_csv)
                max_new_tokens = get_max_new_tokens(config, model_name, prompt_name)
                cfg_cols       = build_cfg_columns(inference_cfg, max_new_tokens)

                print(f"  {model_name} | {prompt_name}")

                all_prompts = [format_prompt(template, p) for p in pairs]
                result_rows = []
                pair_idx    = 0

                try:
                    for batch_outputs in batched_inference(all_prompts, tokenizer, model, model_info, inference_cfg, max_new_tokens):

                        for output in batch_outputs:
                            pair = pairs[pair_idx]

                            # --- Output parsing ---
                            try:
                                parsed  = parse_output(output["raw_output"])
                                if should_retry_parse(parsed):
                                    retry_max_new_tokens = get_retry_max_new_tokens(config, max_new_tokens)
                                    if retry_max_new_tokens > max_new_tokens:
                                        retry_output = infer_single_prompt(
                                            all_prompts[pair_idx],
                                            tokenizer,
                                            model,
                                            model_info,
                                            inference_cfg,
                                            retry_max_new_tokens,
                                        )
                                        retry_parsed = parse_output(retry_output["raw_output"])
                                        if retry_parsed["parse_status"] == "ok" or (
                                            retry_parsed["answer"] is not None and parsed["answer"] is None
                                        ) or (
                                            retry_parsed["confidence"] is not None and parsed["confidence"] is None
                                        ):
                                            output = retry_output
                                            parsed = retry_parsed

                                out_row = build_output_row(output, parsed)
                            except Exception as e:
                                print(f"    [ERROR] Parsing failed for pair ({pair['var_a']}, {pair['var_b']}): {e}")
                                out_row = empty_output(f"parse_error: {e}")

                            result_rows.append({
                                "run_id":       run_id,
                                **cfg_cols,
                                "dataset":      ds_name,
                                "model":        model_name,
                                "prompt":       prompt_name,
                                "var_a":        pair["var_a"],
                                "var_b":        pair["var_b"],
                                "ground_truth": pair["ground_truth"],
                                "cfg_max_new_tokens": cfg_cols["cfg_max_new_tokens"],
                                **out_row,
                            })
                            pair_idx += 1

                except Exception as e:
                    # Batch-level failure — fill remaining pairs with error rows
                    print(f"    [ERROR] Inference failed at pair {pair_idx}: {e}")
                    print(traceback.format_exc())
                    for pair in pairs[pair_idx:]:
                        result_rows.append({
                            "run_id":       run_id,
                            **cfg_cols,
                            "dataset":      ds_name,
                            "model":        model_name,
                            "prompt":       prompt_name,
                            "var_a":        pair["var_a"],
                            "var_b":        pair["var_b"],
                            "ground_truth": pair["ground_truth"],
                            **empty_output(f"inference_error: {e}"),
                        })

                append_rows(run_csv, result_rows)
                master_csv = append_to_master(output_dir, result_rows)
                errors = sum(1 for r in result_rows if r["error"])
                print(f"    Saved {len(result_rows)} rows ({errors} errors) → {run_csv}")

            free_model(model, tokenizer)

    print(f"\nDone. Results in : {run_dir}")
    print(f"Master file      : {master_csv if 'master_csv' in locals() else output_dir + '/all_results.csv'}")


if __name__ == "__main__":
    run_experiment()
