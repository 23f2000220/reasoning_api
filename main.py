import os
import json
import re
import logging

from flask import Flask, request, jsonify
from openai import OpenAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("solver")

app = Flask(__name__)

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("MODEL", "gpt-4o-mini")
MAX_ATTEMPTS = 3

if not OPENAI_API_KEY:
    logger.warning("OPENAI_API_KEY is not set. LLM calls will fail.")

client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)

SYSTEM_PROMPT = """You are a meticulous arithmetic word-problem solver.

You will be given a word problem that contains a single correct integer answer, and it may contain distractor numbers or facts that are irrelevant to the final calculation. You must:

1. Carefully identify which numbers and operations are actually relevant.
2. Work through the problem step by step, showing your arithmetic explicitly (state each intermediate computation, e.g. "150 * 8 = 1200").
3. Explicitly note which values were distractors and why they were ignored, if any.
4. Compute a single final integer answer. If the true mathematical result is not an integer, round it in the most natural way implied by the problem (e.g. currency rounds to nearest whole unit, counts of people/items round down/up as logically required). Never return a decimal.

Output rules (STRICT):
- Respond with ONLY a single JSON object, no markdown fences, no commentary outside the JSON.
- The JSON object must have EXACTLY two keys: "reasoning" and "answer".
- "reasoning" must be a string of at least 80 characters that shows your step-by-step work.
- "answer" must be a JSON integer (not a string, not a float, no currency symbols, no commas, no units).
- Do not include any other keys.

Example output:
{"reasoning": "Base = 150 * 8 = 1200. Order > 50 so apply 25% discount: 1200 * 0.75 = 900. Add 5% tax: 900 * 1.05 = 945. The km and product-line counts are irrelevant.", "answer": 945}"""


def extract_json(text):
    """Try to pull a JSON object out of raw LLM text output."""
    if not text:
        return None
    cleaned = text.strip()
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.IGNORECASE)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fall back: extract the first {...} block
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


def validate_shape(obj):
    """Validate the strict output contract. Returns (is_valid, reason)."""
    if not isinstance(obj, dict):
        return False, "Response is not a JSON object"

    keys = set(obj.keys())
    if keys != {"reasoning", "answer"}:
        return False, f"Expected exactly keys [reasoning, answer], got {sorted(keys)}"

    reasoning = obj.get("reasoning")
    if not isinstance(reasoning, str) or len(reasoning) < 80:
        return False, "reasoning must be a string of at least 80 characters"

    answer = obj.get("answer")
    # bool is a subclass of int in Python -- explicitly reject it
    if isinstance(answer, bool) or not isinstance(answer, int):
        return False, "answer must be a JSON integer"

    return True, None


def call_llm(problem, prior_failure_note=None):
    user_content = f"Problem: {problem}"
    if prior_failure_note:
        user_content = (
            f"Your previous response was invalid: {prior_failure_note}. "
            f"Respond again following the exact output contract.\n\n{user_content}"
        )

    completion = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    )
    return completion.choices[0].message.content


def solve_with_retries(problem):
    last_reason = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            content = call_llm(problem, last_reason)
        except Exception as exc:  # noqa: BLE001
            last_reason = str(exc)
            logger.warning("Attempt %d LLM call failed: %s", attempt, exc)
            continue

        parsed = extract_json(content)
        if parsed is None:
            last_reason = "Could not parse JSON from model output"
            logger.warning("Attempt %d: %s", attempt, last_reason)
            continue

        valid, reason = validate_shape(parsed)
        if not valid:
            last_reason = reason
            logger.warning("Attempt %d invalid shape: %s", attempt, reason)
            continue

        return {"reasoning": parsed["reasoning"], "answer": int(parsed["answer"])}

    raise RuntimeError(
        f"Failed to get a valid solution after {MAX_ATTEMPTS} attempts. Last error: {last_reason}"
    )


@app.route("/", methods=["GET"])
def root():
    return jsonify({"status": "ok", "service": "arithmetic-solver"})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"})


@app.route("/solve", methods=["POST"])
def solve():
    body = request.get_json(silent=True) or {}
    problem_id = body.get("problem_id")
    problem = body.get("problem")

    if not isinstance(problem, str) or not problem.strip():
        return jsonify({"error": "Missing or invalid 'problem' field"}), 400

    try:
        result = solve_with_retries(problem)
        return jsonify(result), 200
    except Exception as exc:  # noqa: BLE001
        logger.error("Error solving problem_id=%s: %s", problem_id, exc)
        return jsonify({"error": "Failed to solve problem", "detail": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 3000))
    app.run(host="0.0.0.0", port=port)