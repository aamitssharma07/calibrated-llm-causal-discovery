# parser.py
# Parses raw LLM output strings into structured fields: answer, confidence,
# reasoning, and parse_status.
# Handles common model output formats without changing the research prompts:
#   1. Labeled  — "Answer: Yes / Confidence: 85% / Reasoning: ..."
#   2. Prompt echo labels — "Answer (Yes/No, Confidence%): No, 50%"
#   3. Compact  — "Yes, 85%"  (zero-shot / few-shot prompts)
#   4. Fallback — first Yes/No outside format labels

import re

ANSWER_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)
CONFIDENCE_UNIT = r"(?:%|percent\b)"
OPTIONAL_CONFIDENCE_UNIT = rf"(?:\s*{CONFIDENCE_UNIT})?"
CONFIDENCE_RE = re.compile(rf"\b(\d{{1,3}})\s*{CONFIDENCE_UNIT}", re.IGNORECASE)
THINK_CLOSE_RE = re.compile(r"</think\s*>", re.IGNORECASE)


def _normalize_text(text: str) -> str:
    """Normalize common generation artifacts before parsing."""
    replacements = {
        "\u0120": " ",   # "Ġ" GPT2/SentencePiece visible-space artifact
        "\u010a": "\n",  # "Ċ" visible-newline artifact
        "\r\n": "\n",
        "\r": "\n",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    # Remove simple markdown emphasis around labels/content.
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"__(.*?)__", r"\1", text)
    # Collapse noisy internal spacing created by artifact replacement.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def _drop_hidden_thinking(text: str) -> str:
    """
    DeepSeek R1-style outputs can decode without an opening <think> token but
    still include a closing </think>. Keep only the final answer section.
    """
    matches = list(THINK_CLOSE_RE.finditer(text))
    if not matches:
        return text
    return text[matches[-1].end():].strip()


def _cap_answer(value: str | None) -> str | None:
    if value is None:
        return None
    return value.capitalize()


def _valid_confidence(value: str | int | None) -> int | None:
    if value is None:
        return None
    val = int(value)
    return val if 0 <= val <= 100 else None


def _remove_format_labels(text: str) -> str:
    """Hide Yes/No words that appear only inside output-format instructions."""
    text = re.sub(r"\bAnswer\s*\([^)]*\)\s*:", "Answer:", text, flags=re.IGNORECASE)
    text = re.sub(r"\bAnswer\s*\[[^]]*\]\s*:", "Answer:", text, flags=re.IGNORECASE)
    text = re.sub(r"\bYes\s*/\s*No\b", "", text, flags=re.IGNORECASE)
    return text


def _extract_answer(text: str) -> str | None:
    patterns = [
        # "Answer (Yes/No, Confidence%): No, 50%"
        r"\banswer\b\s*(?:\([^)]*\)|\[[^]]*\])?\s*[:\-]\s*(?:['\"])?\s*(yes|no)\b",
        # "The answer is No", "Final answer: Yes"
        r"\b(?:the\s+)?(?:final\s+)?answer\s+(?:is|would\s+be|should\s+be)\s*[:\-]?\s*(yes|no)\b",
        # 'I should answer "No"', "should be No"
        r"\b(?:should\s+answer|should\s+be|would\s+be|is)\s*[:\-]?\s*[\"']?(yes|no)\b",
        # "Prediction: No"
        r"\b(?:prediction|decision|response)\s*[:\-]\s*(yes|no)\b",
        # "A causes B" / "A does not cause B"
        r"\bA\s+does\s+not\s+cause\s+B\b",
        r"\bA\s+causes\s+B\b",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            if m.lastindex:
                return _cap_answer(m.group(1))
            matched = m.group(0).lower()
            if "does not cause" in matched:
                return "No"
            if "causes" in matched:
                return "Yes"

    # Compact answers at the start of a line: "No, 50%" or "Yes."
    m = re.search(
        r"^\s*(?:[-*]\s*)?(?:['\"])?\s*(yes|no)\b(?=\s*(?:[,.;:)\]]|\d|%|$))",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    if m:
        return _cap_answer(m.group(1))

    # Inline compact answer: "..., answer is: No, 80%"
    m = re.search(r"\b(yes|no)\b\s*[,;\-]\s*\d{1,3}\s*(?:%|percent)\b", text, re.IGNORECASE)
    if m:
        return _cap_answer(m.group(1))

    # Conclusion-style fallback, useful for CoT outputs.
    m = re.search(
        r"\b(?:therefore|thus|hence|so|conclusion)\b[^.:\n]{0,80}\b(yes|no)\b",
        text,
        re.IGNORECASE,
    )
    if m:
        return _cap_answer(m.group(1))

    cleaned = _remove_format_labels(text)
    m = ANSWER_RE.search(cleaned)
    return _cap_answer(m.group(1)) if m else None


def _extract_confidence(text: str) -> int | None:
    patterns = [
        rf"\bconfidence\b\s*(?:\([^)]*\))?\s*[:\-]?\s*(\d{{1,3}}){OPTIONAL_CONFIDENCE_UNIT}",
        rf"\b(?:yes|no)\b\s*[,;\-]\s*(\d{{1,3}}){OPTIONAL_CONFIDENCE_UNIT}",
        rf"\b(?:confidence|confident)\b[^.\n]{{0,40}}\b(\d{{1,3}}){OPTIONAL_CONFIDENCE_UNIT}",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            confidence = _valid_confidence(m.group(1))
            if confidence is not None:
                return confidence

    for m in CONFIDENCE_RE.finditer(text):
        confidence = _valid_confidence(m.group(1))
        if confidence is not None:
            return confidence

    qualitative_patterns = [
        (r"\bconfidence\b[^.\n]{0,30}\bvery high\b", 95),
        (r"\bconfidence\b[^.\n]{0,30}\bhigh\b", 85),
        (r"\bconfidence\b[^.\n]{0,30}\bmoderate\b", 65),
        (r"\bconfidence\b[^.\n]{0,30}\blow\b", 35),
    ]
    for pattern, mapped_value in qualitative_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return mapped_value
    return None


def _extract_reasoning(text: str) -> str | None:
    m = re.search(
        r"\breasoning\b\s*(?:\([^)]*\))?\s*[:\-]\s*(.+)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if m:
        reasoning = m.group(1).strip()
        if not re.search(r"[A-Za-z]", reasoning):
            return None
        return reasoning or None

    # Some models skip the label and put explanation after the compact answer.
    m = re.search(
        rf"^\s*(?:yes|no)\b\s*[,;\-]?\s*(?:\d{{1,3}}{OPTIONAL_CONFIDENCE_UNIT})?\s*[,.;:\-]?\s*(.+)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if m:
        reasoning = m.group(1).strip()
        if not re.search(r"[A-Za-z]", reasoning):
            return None
        return reasoning or None
    return None


def _parse_status(result: dict) -> str:
    if result["answer"] is None and result["confidence"] is None:
        return "missing_answer_confidence"
    if result["answer"] is None:
        return "missing_answer"
    if result["confidence"] is None:
        return "missing_confidence"
    return "ok"


def parse_output(raw_output: str) -> dict:
    result = {"answer": None, "confidence": None, "reasoning": None, "parse_status": "empty_output"}
    if not raw_output:
        return result

    full_text = _normalize_text(raw_output)
    text = _drop_hidden_thinking(full_text)
    result["answer"] = _extract_answer(text)
    result["confidence"] = _extract_confidence(text)
    if result["answer"] is not None and result["confidence"] is None and text != full_text:
        result["confidence"] = _extract_confidence(full_text)
    result["reasoning"] = _extract_reasoning(text)
    result["parse_status"] = _parse_status(result)
    return result
