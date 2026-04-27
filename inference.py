# inference.py
# Handles loading HuggingFace models with PyTorch and running batched inference.
# For each prompt returns BOTH:
#   - generated text (Yes/No + confidence from model's own words)
#   - token probabilities for "Yes" and "No" at the first Yes/No decision token position

import os
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Generator

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16":  torch.float16,
    "float32":  torch.float32,
}

YES_FORMS = ["Yes", " Yes", "yes", " yes", "YES"]
NO_FORMS  = ["No",  " No",  "no",  " no",  "NO"]

# System prompt enforces strict output format across all model families.
# /no_think disables Qwen3's chain-of-thought thinking mode.
SYSTEM_PROMPT = (
    "/no_think\n"
    "You are a causal reasoning expert. "
    "You must begin your response with the exact answer format shown in the question. "
    "If the question asks for reasoning, place it only after the answer and confidence lines. "
    "Otherwise do not add extra text."
)

DEEPSEEK_SYSTEM_PROMPT = (
    "You are a causal reasoning expert. "
    "Answer immediately. "
    "Your response must begin with the exact answer format requested in the question. "
    "Do not think out loud. "
    "Do not preface with analysis. "
    "If reasoning is requested, give it only after the answer and confidence lines. "
    "Follow the requested format exactly."
)

DEEPSEEK_USER_PREFIX = (
    "Important: answer first. "
    "The answer and confidence lines must come before any reasoning. "
    "Do not add any preamble before the answer.\n\n"
)

# DeepSeek R1 can wrap thinking in <think>...</think>, and decoded text may
# retain only the closing tag. Strip hidden thinking before saving raw output.
import re as _re
THINK_CLOSE_RE = _re.compile(r"</think\s*>", flags=_re.IGNORECASE)


def _strip_thinking(text: str) -> str:
    text = _re.sub(r"<think>.*?</think\s*>", "", text, flags=_re.DOTALL | _re.IGNORECASE)
    matches = list(THINK_CLOSE_RE.finditer(text))
    if matches:
        text = text[matches[-1].end():]
    return text.strip()


def _post_thinking_step(tokenizer, generated_ids) -> int:
    """
    Return the first generated-token index after the last </think> marker.
    This keeps logit confidence aligned with the final answer section that is
    saved in raw_output after hidden reasoning is stripped.
    """
    text = ""
    start = 0
    for idx, token_id in enumerate(generated_ids):
        text += tokenizer.decode([int(token_id)], skip_special_tokens=True)
        if THINK_CLOSE_RE.search(text):
            start = idx + 1
    return start


def get_device_map(device_cfg: str) -> str:
    if device_cfg == "auto":
        return "auto"
    if device_cfg == "cpu":
        return "cpu"
    return device_cfg


def load_model(model_info: dict, inference_cfg: dict) -> tuple:
    hf_id      = model_info["hf_id"]
    device_map = get_device_map(inference_cfg.get("device", "auto"))
    dtype      = DTYPE_MAP.get(inference_cfg.get("dtype", "bfloat16"), torch.bfloat16)

    print(f"    Loading {model_info['name']} | device_map={device_map} | dtype={inference_cfg.get('dtype', 'bfloat16')}")

    tokenizer = AutoTokenizer.from_pretrained(hf_id, padding_side="left", token=HF_TOKEN)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        torch_dtype=dtype,
        device_map=device_map,
        token=HF_TOKEN,
    )
    model.eval()

    return tokenizer, model


def build_system_prompt(model_info: dict) -> str:
    if model_info.get("family") == "DeepSeek":
        return DEEPSEEK_SYSTEM_PROMPT
    return SYSTEM_PROMPT


def build_user_prompt(model_info: dict, prompt_text: str) -> str:
    if model_info.get("family") == "DeepSeek":
        return DEEPSEEK_USER_PREFIX + prompt_text
    return prompt_text


def apply_chat_template(tokenizer, model_info: dict, prompt_text: str) -> str:
    """
    Wrap the prompt in the model's chat template using a strict system prompt.
    Falls back to raw text if the tokenizer has no chat template.
    """
    user_prompt = build_user_prompt(model_info, prompt_text)
    if not hasattr(tokenizer, "apply_chat_template") or tokenizer.chat_template is None:
        return user_prompt

    messages = [
        {"role": "system",    "content": build_system_prompt(model_info)},
        {"role": "user",      "content": user_prompt},
    ]
    template_kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if model_info.get("family") in {"Qwen", "Gemma"}:
        template_kwargs["enable_thinking"] = False

    try:
        return tokenizer.apply_chat_template(messages, **template_kwargs)
    except TypeError:
        template_kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **template_kwargs)


def get_yes_no_token_ids(tokenizer) -> tuple[list[int], list[int]]:
    def single_token_ids(forms):
        ids = []
        for form in forms:
            encoded = tokenizer.encode(form, add_special_tokens=False)
            if len(encoded) == 1:
                ids.append(encoded[0])
        return list(set(ids))
    return single_token_ids(YES_FORMS), single_token_ids(NO_FORMS)


def extract_token_probs(
    scores:   tuple,        # all per-step logits from generation
    yes_ids:  list[int],
    no_ids:   list[int],
) -> dict:
    """
    Scan through generated token positions to find the first step where
    a Yes or No token has meaningful probability. This handles models that
    generate whitespace/newlines before the actual Yes/No answer token.
    """
    nan = float("nan")
    if not scores or (not yes_ids and not no_ids):
        return dict(logit_yes=nan, logit_no=nan,
                    prob_yes_raw=nan, prob_no_raw=nan,
                    prob_yes_norm=nan, prob_no_norm=nan)

    all_ids = set(yes_ids + no_ids)

    # Find the first position where a Yes/No token is the argmax or has highest
    # probability among Yes/No tokens — that's the real decision point
    best_logits = scores[0][0]          # default to first step if none found
    for step_logits in scores:          # step_logits: (batch, vocab) — take item 0 for single prompt
        lgt = step_logits              # shape (batch, vocab); handled per-sample in caller
        break                          # caller passes single-sample logits

    # Recalculate properly — called per sample with shape (vocab,)
    return _compute_probs(scores, yes_ids, no_ids)


def _compute_probs(scores, yes_ids, no_ids) -> dict:
    """Find first meaningful Yes/No position across all generated steps."""
    nan = float("nan")
    chosen = scores[0]   # fallback: first step
    all_ids = set(yes_ids + no_ids)
    best_yes_no_mass = -1.0

    for step in scores:
        # step shape: (batch, vocab) — but we call this per-sample so batch=1
        top_id = step.argmax(dim=-1).item()
        if top_id in all_ids:
            chosen = step
            break
        probs = F.softmax(step.squeeze(0).float(), dim=-1)
        yes_no_mass = sum(probs[i].item() for i in yes_ids) + sum(probs[i].item() for i in no_ids)
        if yes_no_mass > best_yes_no_mass:
            best_yes_no_mass = yes_no_mass
            chosen = step

    # chosen: (batch, vocab) — squeeze to (vocab,)
    logits = chosen.squeeze(0).float()
    vocab_probs = F.softmax(logits, dim=-1)

    logit_yes = max(logits[i].item() for i in yes_ids) if yes_ids else nan
    logit_no  = max(logits[i].item() for i in no_ids)  if no_ids  else nan

    prob_yes_raw = sum(vocab_probs[i].item() for i in yes_ids) if yes_ids else nan
    prob_no_raw  = sum(vocab_probs[i].item() for i in no_ids)  if no_ids  else nan

    total = prob_yes_raw + prob_no_raw
    prob_yes_norm = prob_yes_raw / total if total > 0 else nan
    prob_no_norm  = prob_no_raw  / total if total > 0 else nan

    return {
        "logit_yes":     round(logit_yes,     6),
        "logit_no":      round(logit_no,      6),
        "prob_yes_raw":  round(prob_yes_raw,  6),
        "prob_no_raw":   round(prob_no_raw,   6),
        "prob_yes_norm": round(prob_yes_norm, 6),
        "prob_no_norm":  round(prob_no_norm,  6),
    }


def run_batch(
    prompts:        list[str],
    tokenizer,
    model,
    model_info:     dict,
    inference_cfg:  dict,
    yes_ids:        list[int],
    no_ids:         list[int],
    max_new_tokens: int,
) -> list[dict]:
    first_device = next(model.parameters()).device

    # Apply chat template to every prompt
    formatted = [apply_chat_template(tokenizer, model_info, p) for p in prompts]

    inputs = tokenizer(
        formatted,
        return_tensors="pt",
        padding=True,
        truncation=True,
        add_special_tokens=False,   # chat template already adds them
    ).to(first_device)

    with torch.no_grad():
        generation = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=inference_cfg.get("temperature", 1),
            repetition_penalty=inference_cfg.get("repetition_penalty", 1.1),
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )

    input_len = inputs["input_ids"].shape[1]
    all_ids   = set(yes_ids + no_ids)

    results = []
    for i, out_ids in enumerate(generation.sequences):
        generated_ids = out_ids[input_len:]
        raw = tokenizer.decode(generated_ids, skip_special_tokens=True)
        raw = _strip_thinking(raw)

        # Per-sample scores: list of (vocab,) tensors, one per generated step
        per_sample_scores = [step[i] for step in generation.scores]
        score_start = _post_thinking_step(tokenizer, generated_ids)
        score_steps = per_sample_scores[score_start:]

        # Prefer the first explicit Yes/No step; otherwise fall back to the
        # step with the strongest combined Yes/No probability mass.
        chosen = score_steps[0] if score_steps else None
        best_yes_no_mass = -1.0
        for step in score_steps:
            if step.argmax().item() in all_ids:
                chosen = step
                break
            probs = F.softmax(step.float(), dim=-1)
            yes_no_mass = sum(probs[j].item() for j in yes_ids) + sum(probs[j].item() for j in no_ids)
            if yes_no_mass > best_yes_no_mass:
                best_yes_no_mass = yes_no_mass
                chosen = step

        if chosen is None:
            logit_yes = logit_no = float("nan")
            prob_yes_raw = prob_no_raw = float("nan")
            prob_yes_norm = prob_no_norm = float("nan")
        else:
            vocab_probs  = F.softmax(chosen.float(), dim=-1)
            logit_yes    = max(chosen[j].item() for j in yes_ids) if yes_ids else float("nan")
            logit_no     = max(chosen[j].item() for j in no_ids)  if no_ids  else float("nan")
            prob_yes_raw = sum(vocab_probs[j].item() for j in yes_ids) if yes_ids else float("nan")
            prob_no_raw  = sum(vocab_probs[j].item() for j in no_ids)  if no_ids  else float("nan")
            total        = prob_yes_raw + prob_no_raw
            prob_yes_norm = prob_yes_raw / total if total > 0 else float("nan")
            prob_no_norm  = prob_no_raw  / total if total > 0 else float("nan")

        results.append({
            "raw_output":    raw,
            "logit_yes":     round(logit_yes,     6),
            "logit_no":      round(logit_no,      6),
            "prob_yes_raw":  round(prob_yes_raw,  6),
            "prob_no_raw":   round(prob_no_raw,   6),
            "prob_yes_norm": round(prob_yes_norm, 6),
            "prob_no_norm":  round(prob_no_norm,  6),
            "used_max_new_tokens": max_new_tokens,
        })

    return results


def batched_inference(
    prompts:        list[str],
    tokenizer,
    model,
    model_info:     dict,
    inference_cfg:  dict,
    max_new_tokens: int,
) -> Generator[list[dict], None, None]:
    yes_ids, no_ids = get_yes_no_token_ids(tokenizer)
    batch_size      = inference_cfg.get("batch_size", 32)

    i = 0
    while i < len(prompts):
        batch = prompts[i : i + batch_size]
        try:
            results = run_batch(batch, tokenizer, model, model_info, inference_cfg, yes_ids, no_ids, max_new_tokens)
            yield results
            i += batch_size
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size == 1:
                print(f"  [OOM] batch_size=1 still OOM at prompt {i}, skipping.")
                yield [_empty_result()]
                i += 1
            else:
                batch_size = max(1, batch_size // 2)
                print(f"  [OOM] Reducing batch_size to {batch_size} and retrying ...")


def _empty_result() -> dict:
    return {
        "raw_output":    None,
        "logit_yes":     float("nan"),
        "logit_no":      float("nan"),
        "prob_yes_raw":  float("nan"),
        "prob_no_raw":   float("nan"),
        "prob_yes_norm": float("nan"),
        "prob_no_norm":  float("nan"),
        "used_max_new_tokens": None,
    }


def infer_single_prompt(
    prompt: str,
    tokenizer,
    model,
    model_info: dict,
    inference_cfg: dict,
    max_new_tokens: int,
) -> dict:
    """Run inference for a single prompt and return a single result row."""
    yes_ids, no_ids = get_yes_no_token_ids(tokenizer)
    results = run_batch([prompt], tokenizer, model, model_info, inference_cfg, yes_ids, no_ids, max_new_tokens)
    return results[0]


def free_model(model, tokenizer):
    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
