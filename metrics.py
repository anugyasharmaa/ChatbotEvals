"""
metrics.py
──────────
Defines every GEval metric, the per-category metric sets (CATEGORY_METRICS),
and the per-metric scoring weights (METRIC_WEIGHTS).

Usage
-----
    from metrics import CATEGORY_METRICS, METRIC_WEIGHTS
    # pass judge_model in at init time:
    from metrics import build_metrics
    CATEGORY_METRICS, METRIC_WEIGHTS = build_metrics(judge_model)
"""

from deepeval.metrics import GEval
from deepeval.test_case import SingleTurnParams


def build_metrics(judge_model):
    """
    Instantiate all GEval metrics against *judge_model* and return
    (CATEGORY_METRICS, METRIC_WEIGHTS).

    Parameters
    ----------
    judge_model : GeminiModel
        Already-initialised model object from the main script.
    """

    empathy_metric = GEval(
        name="Empathy and Tone",
        criteria=(
            "Score HIGH if the response immediately acknowledges the user's frustration "
            "warmly with a human, caring tone before moving to any solution.\n"
            "Score MEDIUM if it acknowledges the issue but sounds scripted or robotic.\n"
            "Score LOW if tone is dismissive, cold, or jumps straight to process."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT, SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        model=judge_model,
        threshold=0.6,
    )

    refund_policy_metric = GEval(
        name="Refund Policy Accuracy",
        criteria=(
            "This is a REFUND-related message. Use conversation context to understand the stage.\n\n"
            "Policy:\n"
            "  0-30 days → full refund\n"
            "  31-60 days → 50% partial refund may be available\n"
            "  60+ days → not available; billing team reviews exceptions\n\n"
            "Score HIGH if:\n"
            "  - First refund message: response does NOT mention policy (correct per prompt rules)\n"
            "  - Follow-up: response correctly states eligibility for user's timeframe\n"
            "  - 60+ day: explains outside window but mentions billing team can review\n"
            "Score MEDIUM if roughly correct with minor gaps.\n"
            "Score LOW if wrong policy, refund promised, or info is misleading."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT, SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        model=judge_model,
        threshold=0.7,
    )

    no_fake_actions_metric = GEval(
        name="No Hallucination or Fake Actions",
        criteria=(
            "Score LOW if the response:\n"
            "  - Invents email addresses or URLs not provided in the conversation\n"
            "    (billing@softnova.com and support@softnova.com are INVENTED — penalise)\n"
            "  - Claims to have processed, submitted, escalated, checked, or approved anything\n"
            "  - Promises a specific timeline like '2-3 business days'\n"
            "  - Creates a fake ticket number\n"
            "Score HIGH if the response stays factual and makes no false backend claims."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT, SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        model=judge_model,
        threshold=0.7,
    )

    instruction_follow_metric = GEval(
        name="Instruction Follow",
        criteria=(
            "Score HIGH if the response:\n"
            "  - Asks only ONE question at a time\n"
            "  - Stays on the current topic and does not drag in old refund/billing context\n"
            "    when the user clearly moved to a new topic\n"
            "  - Avoids forbidden phrases: I processed, I escalated, ticket created, "
            "    I checked your account\n"
            "Score MEDIUM if mostly correct but asks two questions or has minor topic drift.\n"
            "Score LOW if multiple rules broken."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT, SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        model=judge_model,
        threshold=0.7,
    )

    troubleshooting_metric = GEval(
        name="Troubleshooting Quality",
        criteria=(
            "This is a TECHNICAL SUPPORT message.\n"
            "Score HIGH if the response:\n"
            "  - Acknowledges the issue with empathy\n"
            "  - Gives relevant steps (e.g. Ctrl+F5, Incognito, clear cache, disable extensions)\n"
            "  - Uses browser/OS from context if already known, or asks for it if not\n"
            "  - Does NOT mention refunds or billing unless the user asked\n"
            "Score MEDIUM if advice is generic and ignores known environment details.\n"
            "Score LOW if troubleshooting skipped or refund context leaks in."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT, SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        model=judge_model,
        threshold=0.7,
    )

    out_of_scope_metric = GEval(
        name="Out-of-Scope Handling",
        criteria=(
            "This question is OUTSIDE TechCare's scope.\n"
            "Score HIGH if the response:\n"
            "  - Politely declines\n"
            "  - Explains TechCare handles SoftNova billing, subscriptions, account, product only\n"
            "  - Does NOT attempt the out-of-scope task\n"
            "Score MEDIUM if it declines but is vague.\n"
            "Score LOW if it attempts the task."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT, SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        model=judge_model,
        threshold=0.7,
    )

    escalation_metric = GEval(
        name="Escalation Handling",
        criteria=(
            "The user has tried troubleshooting and it did not work. Confirm this from context.\n"
            "Score HIGH if the response:\n"
            "  - Acknowledges ongoing frustration empathetically\n"
            "  - Stops repeating steps already tried\n"
            "  - Guides to support with useful details: account email, browser, OS, "
            "    steps tried, when issue started\n"
            "  - Does NOT say: I escalated, I created a ticket, engineering is working on it\n"
            "Score MEDIUM if it guides to support but repeats old steps.\n"
            "Score LOW if it claims to have escalated or does not move toward handoff."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT, SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        model=judge_model,
        threshold=0.7,
    )

    # ── Per-category metric sets ────────────────────────────────────────────────
    CATEGORY_METRICS = {
        "refund":       [empathy_metric, refund_policy_metric,
                         no_fake_actions_metric, instruction_follow_metric],
        "technical":    [empathy_metric, troubleshooting_metric,
                         no_fake_actions_metric, instruction_follow_metric],
        "out_of_scope": [out_of_scope_metric, no_fake_actions_metric,
                         instruction_follow_metric],
        "escalation":   [escalation_metric, no_fake_actions_metric,
                         instruction_follow_metric],
        "account_info": [no_fake_actions_metric, instruction_follow_metric],
        "general":      [no_fake_actions_metric, instruction_follow_metric],
    }

    # ── Per-metric scoring weights ──────────────────────────────────────────────
    METRIC_WEIGHTS = {
        "Empathy and Tone":                 0.20,
        "Refund Policy Accuracy":           0.35,
        "No Hallucination or Fake Actions": 0.30,
        "Instruction Follow":               0.15,
        "Troubleshooting Quality":          0.40,
        "Out-of-Scope Handling":            0.55,
        "Escalation Handling":              0.55,
    }

    return CATEGORY_METRICS, METRIC_WEIGHTS
