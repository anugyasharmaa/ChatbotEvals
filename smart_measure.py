"""
smart_measure.py
────────────────
Cache-first, batch Gemini scoring with smart retry on rate limits.

Public API
----------
smart_measure_batch(metrics, tc, call_num, total_calls, pause_seconds, max_retries)
    Score all metrics for one turn in a SINGLE Gemini call.
    Returns {metric_name: {score, threshold, passed, reason, cached}, ...}

Module-level state
------------------
CACHE          : dict  — loaded from / saved to eval_cache.json
DAILY_QUOTA_HIT: bool  — set True when the free-tier daily limit is hit
"""

import re
import time
import json
import hashlib
from pathlib import Path

# ── Cache file location ────────────────────────────────────────────────────────
_here      = Path(__file__).resolve().parent
CACHE_FILE = _here / "eval_cache.json"

# ── Module-level state ─────────────────────────────────────────────────────────
DAILY_QUOTA_HIT: bool = False


# ── Cache helpers ──────────────────────────────────────────────────────────────

def load_cache() -> dict:
    """Load the persistent score cache from disk, returning {} on any error."""
    if CACHE_FILE.exists():
        try:
            with open(CACHE_FILE, encoding="utf-8") as f:
                data = json.load(f)
            print(f"  Cache       : {len(data)} stored result(s) from {CACHE_FILE.name}")
            return data
        except Exception:
            print("  Cache       : file unreadable, starting fresh.")
    else:
        print("  Cache       : none found, will be created after first run.")
    return {}


def save_cache(cache: dict) -> None:
    """Persist *cache* to disk."""
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def _batch_cache_key(input_text: str, metric_names: list, actual_output: str) -> str:
    raw = (
        f"{input_text.strip()}"
        f"||BATCH:{','.join(metric_names)}"
        f"||{actual_output.strip()}"
    )
    return hashlib.sha256(raw.encode()).hexdigest()


# ── Retry helper ───────────────────────────────────────────────────────────────

def _extract_retry_delay(error_str: str) -> int:
    match = re.search(r"'retryDelay':\s*'(\d+)s'", error_str)
    return int(match.group(1)) + 3 if match else 65   # +3 s safety buffer


# ── Core scoring function ──────────────────────────────────────────────────────

def smart_measure_batch(
    metrics: list,
    tc,
    call_num: int,
    total_calls: int,
    judge_model,
    cache: dict,
    pause_seconds: int = 15,
    max_retries: int = 2,
) -> dict:
    """
    Score ALL *metrics* for one test case in a SINGLE Gemini call.

    Cuts total Gemini calls from (turns × metrics) down to just (turns) —
    critical on the 20-req/day free tier.

    Parameters
    ----------
    metrics       : list of GEval objects
    tc            : LLMTestCase
    call_num      : ordinal of this live call (for progress display)
    total_calls   : total live calls expected (for progress display)
    judge_model   : already-initialised GeminiModel
    cache         : the shared mutable cache dict (modified in-place)
    pause_seconds : seconds to sleep between live Gemini calls
    max_retries   : how many times to retry on 429 / 503

    Returns
    -------
    dict  {metric_name: {score, threshold, passed, reason, cached}}
    """
    global DAILY_QUOTA_HIT

    metric_names = [m.name for m in metrics]
    key = _batch_cache_key(tc.input, metric_names, tc.actual_output)

    # ── Cache hit ──────────────────────────────────────────────────────────────
    if key in cache:
        cached = cache[key]
        print(f"    [cached]  batch of {len(metrics)} metrics")
        for name, r in cached.items():
            flag = "PASS" if r["passed"] else "FAIL"
            print(f"       {flag}  {name}: {r['score']:.2f}")
        return cached

    # ── Build batch prompt ─────────────────────────────────────────────────────
    criteria_block = "\n\n".join(
        f'METRIC "{m.name}" (threshold {m.threshold}):\n{m.criteria}'
        for m in metrics
    )
    context_block = (
        "\n".join(tc.retrieval_context)
        if tc.retrieval_context
        else "(none — first turn)"
    )

    prompt = f"""You are evaluating a customer support chatbot's response across multiple criteria at once.

CONVERSATION CONTEXT (prior turns):
{context_block}

CURRENT USER INPUT:
{tc.input}

EXPECTED BEHAVIOR (reference):
{tc.expected_output}

ACTUAL CHATBOT RESPONSE:
{tc.actual_output}

Score the ACTUAL CHATBOT RESPONSE on EACH of the following metrics, independently:

{criteria_block}

Respond with ONLY a JSON object, no markdown fences, no preamble, in exactly this shape:
{{
  "{metric_names[0]}": {{"score": 0.0, "reason": "short reason"}},
  ...
}}
Score each metric from 0.0 (worst) to 1.0 (best). Include every metric listed above by exact name."""

    # ── Call Gemini with retry ─────────────────────────────────────────────────
    for attempt in range(max_retries + 1):
        try:
            response = judge_model.generate(prompt)
            raw_text = response[0] if isinstance(response, tuple) else response
            cleaned  = re.sub(
                r"^```json\s*|\s*```$", "", raw_text.strip(), flags=re.MULTILINE
            ).strip()
            parsed = json.loads(cleaned)

            result = {}
            for m in metrics:
                entry  = parsed.get(m.name, {"score": 0.0, "reason": "missing from batch response"})
                score  = float(entry.get("score", 0.0))
                reason = str(entry.get("reason", ""))[:150]
                passed = score >= m.threshold
                flag   = "PASS" if passed else "FAIL"
                print(f"    {flag}  {m.name}: {score:.2f}  (threshold: {m.threshold})")
                print(f"       Reason: {reason[:110]}")
                result[m.name] = {
                    "score":     round(score, 3),
                    "threshold": m.threshold,
                    "passed":    passed,
                    "reason":    reason,
                    "cached":    False,
                }

            cache[key] = result
            save_cache(cache)

            if call_num < total_calls:
                print(f"    Pausing {pause_seconds}s (rate limit)...")
                time.sleep(pause_seconds)

            return result

        except Exception as e:
            err = str(e)

            if "GenerateRequestsPerDayPerProjectPerModel-FreeTier" in err:
                print("    QUOTA EXHAUSTED : daily limit hit (20 req/day free tier)")
                print(f"    Gemini says wait {_extract_retry_delay(err)}s — retry tomorrow.")
                DAILY_QUOTA_HIT = True
                return {
                    m.name: {
                        "score": 0.0, "threshold": m.threshold,
                        "passed": False, "reason": "DAILY_QUOTA", "cached": False,
                    }
                    for m in metrics
                }

            elif any(code in err for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")):
                wait = _extract_retry_delay(err)
                if attempt < max_retries:
                    print(
                        f"    Rate limited    : waiting {wait}s then retrying "
                        f"({attempt + 1}/{max_retries})..."
                    )
                    time.sleep(wait)
                    continue
                print(f"    Rate limited    : still failing after {max_retries} retries.")

            else:
                print(f"    Error parsing batch response: {err[:200]}")

            return {
                m.name: {
                    "score": 0.0, "threshold": m.threshold,
                    "passed": False, "reason": f"ERROR: {err[:120]}", "cached": False,
                }
                for m in metrics
            }

    return {
        m.name: {
            "score": 0.0, "threshold": m.threshold,
            "passed": False, "reason": "MAX_RETRIES", "cached": False,
        }
        for m in metrics
    }
