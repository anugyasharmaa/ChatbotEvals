"""
TechCare Eval v3 — Conversation-Aware + Cache + Smart Retry
=============================================================

Module structure
────────────────
  ground_truth.py   — GROUND_TRUTH dict + find_expected()
  category_map.py   — CATEGORY_MAP dict + find_category()
  metrics.py        — GEval metric objects, CATEGORY_METRICS, METRIC_WEIGHTS
  test_cases.py     — build_all_test_cases()
  smart_measure.py  — cache helpers + smart_measure_batch()
  test_chatbot.py   — entry point (this file): env, CSV, run_eval, main

FILES PRODUCED:
  eval_cache.json      — grows over time; safe to delete to force re-run
  eval_results_v3.json — full results of latest run

RUN:
  pip install deepeval pandas python-dotenv
  python test_chatbot.py
"""

import os, sys, time, json
import requests
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

from deepeval.models import GeminiModel

# ── Local modules ──────────────────────────────────────────────────────────────
from metrics      import build_metrics
from test_cases   import build_all_test_cases
from smart_measure import (
    load_cache, save_cache,
    smart_measure_batch,
    DAILY_QUOTA_HIT as _DAILY_QUOTA_HIT,
)
import smart_measure   # we mutate smart_measure.DAILY_QUOTA_HIT directly

# ──────────────────────────────────────────────────────────────────────────────
# 0.  ENV
# ──────────────────────────────────────────────────────────────────────────────
_here = Path(__file__).resolve().parent
load_dotenv(_here / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
print(f"  Gemini key  : {'loaded' if GEMINI_API_KEY else 'MISSING'}")
if not GEMINI_API_KEY:
    print("  Get a free key at: https://aistudio.google.com/apikey")
    sys.exit(1)

OPENWEBUI_API_KEY = os.getenv("OPENWEBUI_API_KEY")
OPENWEBUI_URL     = os.getenv("OPENWEBUI_URL", "http://localhost:3000").rstrip("/")
OPENWEBUI_MODEL   = os.getenv("OPENWEBUI_MODEL")

LIVE_BOT_ENABLED = bool(OPENWEBUI_API_KEY and OPENWEBUI_MODEL)
print(f"  Live bot    : {'enabled (Open WebUI)' if LIVE_BOT_ENABLED else 'disabled (using CSV answers)'}")
if LIVE_BOT_ENABLED:
    print(f"  URL         : {OPENWEBUI_URL}")
    print(f"  Model       : {OPENWEBUI_MODEL}")

# ──────────────────────────────────────────────────────────────────────────────
# 1.  CACHE
# ──────────────────────────────────────────────────────────────────────────────
CACHE = load_cache()

# ──────────────────────────────────────────────────────────────────────────────
# 2.  JUDGE MODEL + METRICS
# ──────────────────────────────────────────────────────────────────────────────
judge_model = GeminiModel(model="gemini-2.5-flash", api_key=GEMINI_API_KEY)
CATEGORY_METRICS, METRIC_WEIGHTS = build_metrics(judge_model)

# ──────────────────────────────────────────────────────────────────────────────
# 3.  LOAD CSV — detect conversations from blank rows
# ──────────────────────────────────────────────────────────────────────────────
CSV_FILE = _here / "DEEp_eval_csv_file_-_Sheet1.csv"
if not CSV_FILE.exists():
    print(f"  Error: CSV not found: {CSV_FILE}")
    sys.exit(1)

raw = pd.read_csv(CSV_FILE)
raw.columns = ["Question", "Poolside", "OpenAI", "CorrectAnswer", "PassFail", "AltResponse"]

conversations = []
current_conv  = []

for _, row in raw.iterrows():
    q  = str(row["Question"]).strip() if pd.notna(row["Question"]) else ""
    ai = str(row["OpenAI"]).strip()   if pd.notna(row["OpenAI"])   else ""
    if not q and not ai:
        if current_conv:
            conversations.append(current_conv)
            current_conv = []
    elif q and ai:
        current_conv.append(row.to_dict())

if current_conv:
    conversations.append(current_conv)

print(f"\n  Found {len(conversations)} conversation(s):")
for i, turns in enumerate(conversations):
    print(f"   Conv {i + 1}: {len(turns)} turn(s)")
    for t in turns:
        print(f"      → {str(t['Question'])[:70]}")
print()

# ──────────────────────────────────────────────────────────────────────────────
# 4.  LIVE BOT helpers
# ──────────────────────────────────────────────────────────────────────────────
def call_live_bot(question: str, prior_context: list) -> str:
    """Send question + conversation history to Open WebUI and return the reply."""
    messages = []

    for ctx in prior_context:
        parts          = ctx.split(" | Assistant: ")
        user_part      = parts[0].replace("User: ", "").strip()
        assistant_part = parts[1].strip() if len(parts) > 1 else ""
        messages.append({"role": "user",      "content": user_part})
        messages.append({"role": "assistant", "content": assistant_part})

    messages.append({"role": "user", "content": question})

    payload = {
        "model":    OPENWEBUI_MODEL,
        "messages": messages,
        "stream":   False,
    }

    for attempt in range(2):
        try:
            resp = requests.post(
                f"{OPENWEBUI_URL}/api/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENWEBUI_API_KEY}",
                    "Content-Type":  "application/json",
                },
                json=payload,
                timeout=120,
            )
            if not resp.ok:
                try:
                    detail = resp.json()
                except Exception:
                    detail = resp.text
                raise RuntimeError(f"{resp.status_code} {resp.reason}: {detail}")

            data = resp.json()
            break
        except requests.exceptions.Timeout:
            if attempt == 0:
                print("    Timeout     : retrying once...")
                continue
            return "[BOT ERROR: timed out twice after 120s each]"
        except Exception as e:
            print(f"    Error       : {e}")
            return f"[BOT ERROR: {str(e)[:120]}]"

    try:
        if "choices" in data:
            return data["choices"][0]["message"]["content"].strip()
        elif "message" in data and isinstance(data["message"], dict):
            return data["message"].get("content", "").strip()
        elif "content" in data:
            return str(data["content"]).strip()
        else:
            print(f"    Warning     : unexpected response shape: {json.dumps(data)[:500]}")
            raise KeyError(f"No recognizable reply field in response: {list(data.keys())}")
    except Exception as e:
        print(f"    Error       : {e}")
        return f"[BOT ERROR: {str(e)[:120]}]"


def warm_up_live_bot(retries: int = 3, delay: int = 3) -> bool:
    """Fire one throwaway request so Open WebUI's session pool is ready."""
    print("  Warming up Open WebUI (initializing session pool)...")
    for attempt in range(1, retries + 1):
        reply = call_live_bot("hello", [])
        if not reply.startswith("[BOT ERROR"):
            print("  Warm-up OK  : live bot is ready.")
            return True
        print(f"  Warm-up     : attempt {attempt}/{retries} failed: {reply[:100]}")
        time.sleep(delay)
    print("  Warm-up     : did not succeed after retries, proceeding anyway.")
    return False

# ──────────────────────────────────────────────────────────────────────────────
# 5.  RUN EVAL
# ──────────────────────────────────────────────────────────────────────────────
def _batch_cache_key_local(input_text, metric_names, actual_output):
    """Re-use the same key logic as smart_measure for pre-counting cached turns."""
    import hashlib
    raw = f"{input_text.strip()}||BATCH:{','.join(metric_names)}||{actual_output.strip()}"
    return hashlib.sha256(raw.encode()).hexdigest()


def run_eval(test_cases_with_meta, pause_seconds: int = 15):
    live_calls = 0
    for tc, _, metrics in test_cases_with_meta:
        k = _batch_cache_key_local(tc.input, [m.name for m in metrics], tc.actual_output)
        if k not in CACHE:
            live_calls += 1

    total_metric_calls = sum(len(m) for _, _, m in test_cases_with_meta)
    total_turns        = len(test_cases_with_meta)
    cached_turns       = total_turns - live_calls
    est_min            = (live_calls * pause_seconds) // 60

    print(
        f"\n  {total_turns} turns  |  "
        f"{total_metric_calls} total metrics (batched into {total_turns} Gemini calls)"
    )
    print(
        f"  {cached_turns} cached  |  "
        f"{live_calls} live Gemini calls  |  ~{est_min} min\n"
    )
    print("-" * 70)

    results  = []
    call_num = 0

    for tc, category, metrics in test_cases_with_meta:
        if smart_measure.DAILY_QUOTA_HIT:
            print(f"\n  Skipping (daily quota): {tc.name}")
            results.append(_skipped_result(tc, category, metrics))
            continue

        ctx_count = len(tc.retrieval_context) if tc.retrieval_context else 0
        print(f"\n  {tc.name}")
        print(f"  Category    : {category}")
        print(f"  Context     : {ctx_count} prior turn(s) passed to judge")
        print(f"  Metrics     : {[m.name for m in metrics]}")

        k = _batch_cache_key_local(tc.input, [m.name for m in metrics], tc.actual_output)
        if k not in CACHE:
            call_num += 1
            print(f"\n  [live {call_num}/{live_calls}] batch of {len(metrics)} metrics")
        else:
            print(f"\n  [cached]    batch of {len(metrics)} metrics")

        row_scores = smart_measure_batch(
            metrics, tc, call_num, live_calls,
            judge_model, CACHE, pause_seconds,
        )

        # Weighted score for this turn
        w_num, w_den = 0.0, 0.0
        for mname, mdata in row_scores.items():
            w      = METRIC_WEIGHTS.get(mname, 0.25)
            w_num += mdata["score"] * w
            w_den += w
        weighted = round(w_num / w_den, 3) if w_den > 0 else 0.0

        results.append({
            "name":            tc.name,
            "category":        category,
            "input":           tc.input,
            "actual_output":   tc.actual_output[:300],
            "expected_output": tc.expected_output[:300],
            "context_turns":   ctx_count,
            "metrics":         row_scores,
            "weighted_score":  weighted,
        })

    return results


def _skipped_result(tc, category, metrics):
    return {
        "name":           tc.name,
        "category":       category,
        "input":          tc.input,
        "actual_output":  tc.actual_output[:200],
        "expected_output":tc.expected_output[:200],
        "context_turns":  len(tc.retrieval_context) if tc.retrieval_context else 0,
        "metrics": {
            m.name: {
                "score": 0.0, "threshold": m.threshold,
                "passed": False, "reason": "SKIPPED_QUOTA", "cached": False,
            }
            for m in metrics
        },
        "weighted_score": 0.0,
    }

# ──────────────────────────────────────────────────────────────────────────────
# 6.  PRINT SUMMARY
# ──────────────────────────────────────────────────────────────────────────────
def print_summary(results):
    print("\n" + "=" * 70)
    print("SCORE SUMMARY — GPT-oss-120b | Per Turn")
    print("=" * 70)

    all_scores = {}
    all_passed = {}

    for r in results:
        is_skipped = any(
            v.get("reason", "") in ("DAILY_QUOTA", "SKIPPED_QUOTA")
            for v in r["metrics"].values()
        )
        ctx   = f" | {r['context_turns']} prior turns" if r["context_turns"] else ""
        label = " [QUOTA SKIPPED]" if is_skipped else ""
        print(f"\n  [{r['category']:12}]{ctx}  {r['input'][:55]}{label}")

        for mname, mdata in r["metrics"].items():
            if mdata.get("reason", "") in ("DAILY_QUOTA", "SKIPPED_QUOTA"):
                continue
            src  = "[cached]" if mdata.get("cached") else "[live]  "
            flag = "PASS" if mdata["passed"] else "FAIL"
            print(
                f"     {flag}  {src}  {mname:<40} {mdata['score']:.2f}  "
                f"(threshold {mdata['threshold']})"
            )
            all_scores.setdefault(mname, []).append(mdata["score"])
            all_passed.setdefault(mname, []).append(mdata["passed"])

        print(f"     {'Weighted Score':<52} {r['weighted_score']:.2f}")

    if all_scores:
        print("\n" + "=" * 70)
        print("OVERALL AVERAGES — GPT-oss-120b  (scored turns only)")
        print("=" * 70)
        ow, od = 0.0, 0.0
        for mname, scores in all_scores.items():
            avg    = sum(scores) / len(scores)
            passed = sum(all_passed[mname])
            total  = len(scores)
            w      = METRIC_WEIGHTS.get(mname, 0.25)
            ow    += avg * w
            od    += w
            print(f"  {mname:<40} avg={avg:.2f}  pass={passed}/{total}")
        if od > 0:
            print(f"\n  {'OVERALL WEIGHTED SCORE':<40} {ow / od:.2f}")

# ──────────────────────────────────────────────────────────────────────────────
# 7.  MAIN
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("TechCare Eval v3 — Conversation-Aware + Cache + Smart Retry")
    print("Judge  : gemini-2.5-flash (free via Google AI Studio)")
    print("Model  : GPT-oss-120b")
    print("=" * 70)

    print("\n  Building conversation-aware test cases...")
    if LIVE_BOT_ENABLED:
        warm_up_live_bot()

    test_cases_with_meta = build_all_test_cases(
        conversations, CATEGORY_METRICS, call_live_bot
    )

    results = run_eval(test_cases_with_meta, pause_seconds=15)

    print_summary(results)

    out_json = _here / "eval_results_v3.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved  : {out_json}")
    print(f"  Cache updated  : {smart_measure.CACHE_FILE.name}  ({len(CACHE)} entries)")

    if smart_measure.DAILY_QUOTA_HIT:
        scored = sum(
            1 for r in results
            if not any(
                v.get("reason", "") in ("DAILY_QUOTA", "SKIPPED_QUOTA")
                for v in r["metrics"].values()
            )
        )
        print(f"\n  WARNING: Daily quota hit after {scored}/{len(results)} turns.")
        print("  Run again tomorrow — cached turns will load instantly.")
    else:
        print("\n  Eval complete.")
