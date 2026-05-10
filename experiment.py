# experiment.py
# Orchestrates the full experiment: load config → datasets → models → prompts → inference → save.
# All heavy logic lives in the module files; this file only coordinates.
# Errors at every level are caught, logged, and stored in results — the script never stops mid-run.

import yaml
import traceback
from datetime import datetime
import os
import argparse
import pickle
import subprocess
import sys
import tempfile
import time
from tqdm.auto import tqdm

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
    if parallel_models_enabled(config):
        devices = get_parallel_devices(config)
        assert devices, "parallel_models.enabled is true but parallel_models.devices is empty"


def get_parallel_cfg(config: dict) -> dict:
    return config.get("parallel_models", {})


def parallel_models_enabled(config: dict) -> bool:
    parallel_cfg = get_parallel_cfg(config)
    return bool(parallel_cfg.get("enabled"))


def get_parallel_devices(config: dict) -> list[str]:
    parallel_cfg = get_parallel_cfg(config)
    devices = parallel_cfg.get("devices", [])
    return [str(device) for device in devices]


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


def run_model_for_dataset(
    dataset_path: str,
    model_name: str,
    prompt_names: list[str],
    config: dict,
    run_id: str,
    output_dir: str,
    device_override: str | None = None,
) -> dict:
    inference_cfg = dict(config.get("inference", {}))
    if device_override is not None:
        if device_override.startswith("cuda:"):
            os.environ["CUDA_VISIBLE_DEVICES"] = device_override.split(":", 1)[1]
            inference_cfg["device"] = "auto"
        else:
            inference_cfg["device"] = device_override

    ds = load_dataset(dataset_path)
    ds_name = dataset_name(dataset_path)
    pairs = get_all_pairs(ds)
    model_info = MODEL_REGISTRY[model_name]
    tokenizer, model = load_model(model_info, inference_cfg)
    run_dir = make_run_dir(output_dir, run_id)
    all_result_rows = []
    prompt_summaries = []

    try:
        for prompt_name in prompt_names:
            template = PROMPT_REGISTRY[prompt_name]
            run_csv = get_run_csv_path(run_dir, ds_name, model_name, prompt_name)
            init_run_csv(run_csv)
            max_new_tokens = get_max_new_tokens(config, model_name, prompt_name)
            cfg_cols = build_cfg_columns(inference_cfg, max_new_tokens)

            print(f"  {model_name} | {prompt_name} | device={inference_cfg.get('device', 'auto')}", flush=True)

            all_prompts = [format_prompt(template, p) for p in pairs]
            result_rows = []
            pair_idx = 0
            progress = tqdm(
                total=len(pairs),
                desc=f"{model_name} | {prompt_name}",
                unit="pair",
                dynamic_ncols=True,
                leave=False,
            )

            try:
                for batch_outputs in batched_inference(all_prompts, tokenizer, model, model_info, inference_cfg, max_new_tokens):
                    for output in batch_outputs:
                        pair = pairs[pair_idx]
                        try:
                            parsed = parse_output(output["raw_output"])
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
                            print(f"    [ERROR] Parsing failed for pair ({pair['var_a']}, {pair['var_b']}): {e}", flush=True)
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
                        progress.update(1)

            except Exception as e:
                print(f"    [ERROR] Inference failed at pair {pair_idx}: {e}", flush=True)
                print(traceback.format_exc(), flush=True)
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
                    progress.update(1)
            finally:
                progress.close()

            append_rows(run_csv, result_rows)
            errors = sum(1 for row in result_rows if row["error"])
            prompt_summaries.append({
                "run_csv": str(run_csv),
                "rows": len(result_rows),
                "errors": errors,
            })
            all_result_rows.extend(result_rows)

    finally:
        free_model(model, tokenizer)

    return {
        "dataset": ds_name,
        "model": model_name,
        "result_rows": all_result_rows,
        "prompt_summaries": prompt_summaries,
    }


def run_dataset_sequential(
    dataset_path: str,
    prompt_names: list[str],
    model_names: list[str],
    config: dict,
    run_id: str,
    run_dir,
    output_dir: str,
):
    master_csv = None
    ds_name = None
    pairs = None

    try:
        ds = load_dataset(dataset_path)
        ds_name = dataset_name(dataset_path)
        pairs = get_all_pairs(ds)
        print(f"\nDataset: {ds_name} | {len(pairs)} pairs")
    except Exception as e:
        print(f"[ERROR] Failed to load dataset {dataset_path}: {e}")
        return master_csv

    for model_name in model_names:
        try:
            result = run_model_for_dataset(dataset_path, model_name, prompt_names, config, run_id, output_dir)
        except Exception as e:
            print(f"[ERROR] Failed to load model {model_name}: {e}")
            print(traceback.format_exc())
            continue

        for summary in result["prompt_summaries"]:
            print(f"    Saved {summary['rows']} rows ({summary['errors']} errors) -> {summary['run_csv']}")
        master_csv = append_to_master(output_dir, result["result_rows"])

    return master_csv


def run_dataset_parallel(
    dataset_path: str,
    prompt_names: list[str],
    model_names: list[str],
    config: dict,
    run_id: str,
    run_dir,
    output_dir: str,
    config_path: str,
):
    try:
        ds = load_dataset(dataset_path)
        ds_name = dataset_name(dataset_path)
        pairs = get_all_pairs(ds)
        print(f"\nDataset: {ds_name} | {len(pairs)} pairs")
    except Exception as e:
        print(f"[ERROR] Failed to load dataset {dataset_path}: {e}")
        return None

    devices = get_parallel_devices(config)
    if not devices:
        raise ValueError("parallel_models.enabled is true but no devices were configured.")

    master_csv = None
    pending: dict = {}
    model_iter = iter(model_names)

    def submit_next(device: str) -> bool:
        try:
            model_name = next(model_iter)
        except StopIteration:
            return False

        fd, result_path = tempfile.mkstemp(prefix=f"{model_name}_", suffix=".pkl")
        os.close(fd)

        env = os.environ.copy()
        if device.startswith("cuda:"):
            env["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]

        cmd = [
            sys.executable,
            "experiment.py",
            "--config",
            config_path,
            "--worker-model",
            model_name,
            "--worker-dataset",
            dataset_path,
            "--worker-run-id",
            run_id,
            "--worker-output-dir",
            output_dir,
            "--worker-result-path",
            result_path,
        ]

        proc = subprocess.Popen(cmd, cwd=os.getcwd(), env=env)
        pending[proc.pid] = {
            "process": proc,
            "model_name": model_name,
            "device": device,
            "result_path": result_path,
        }
        print(f"  Scheduled {model_name} on {device}")
        return True

    for device in devices:
        if not submit_next(device):
            break

    while pending:
        finished_pids = []
        finished_devices = []
        for pid, info in list(pending.items()):
            proc = info["process"]
            returncode = proc.poll()
            if returncode is None:
                continue

            finished_pids.append(pid)
            finished_devices.append(info["device"])
            model_name = info["model_name"]
            device = info["device"]
            result_path = info["result_path"]

            try:
                if returncode != 0:
                    print(f"[ERROR] Parallel worker failed for {model_name} on {device} with exit code {returncode}")
                else:
                    with open(result_path, "rb") as fh:
                        result = pickle.load(fh)
                    for summary in result["prompt_summaries"]:
                        print(f"    Saved {summary['rows']} rows ({summary['errors']} errors) -> {summary['run_csv']}")
                    master_csv = append_to_master(output_dir, result["result_rows"])
            except Exception as e:
                print(f"[ERROR] Failed to collect worker result for {model_name} on {device}: {e}")
                print(traceback.format_exc())
            finally:
                if os.path.exists(result_path):
                    os.remove(result_path)

        for pid in finished_pids:
            pending.pop(pid, None)

        for device in finished_devices:
            submit_next(device)

        if pending:
            time.sleep(1.0)

    return master_csv


def run_worker(
    config_path: str,
    dataset_path: str,
    model_name: str,
    run_id: str,
    output_dir: str,
    result_path: str,
):
    config = load_config(config_path)
    validate_config(config)
    prompt_names = config["prompts"]
    result = run_model_for_dataset(
        dataset_path=dataset_path,
        model_name=model_name,
        prompt_names=prompt_names,
        config=config,
        run_id=run_id,
        output_dir=output_dir,
    )
    with open(result_path, "wb") as fh:
        pickle.dump(result, fh)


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
    if parallel_models_enabled(config):
        print(f"Parallel : {get_parallel_devices(config)}")
    print("-" * 60)

    for dataset_path in dataset_paths:
        if parallel_models_enabled(config):
            master_csv = run_dataset_parallel(
                dataset_path,
                prompt_names,
                model_names,
                config,
                run_id,
                run_dir,
                output_dir,
                config_path,
            )
        else:
            master_csv = run_dataset_sequential(
                dataset_path,
                prompt_names,
                model_names,
                config,
                run_id,
                run_dir,
                output_dir,
            )

    print(f"\nDone. Results in : {run_dir}")
    print(f"Master file      : {master_csv if 'master_csv' in locals() else output_dir + '/all_results.csv'}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Run causal discovery experiments.")
    cli.add_argument("--config", default="config.yaml", help="Path to config file")
    cli.add_argument("--worker-model", help="Internal worker mode: single model name")
    cli.add_argument("--worker-dataset", help="Internal worker mode: dataset path")
    cli.add_argument("--worker-run-id", help="Internal worker mode: run id")
    cli.add_argument("--worker-output-dir", help="Internal worker mode: output directory")
    cli.add_argument("--worker-result-path", help="Internal worker mode: pickle file for returning results")
    args = cli.parse_args()

    if args.worker_model:
        run_worker(
            config_path=args.config,
            dataset_path=args.worker_dataset,
            model_name=args.worker_model,
            run_id=args.worker_run_id,
            output_dir=args.worker_output_dir,
            result_path=args.worker_result_path,
        )
    else:
        run_experiment(args.config)
