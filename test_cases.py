"""
test_cases.py
─────────────
Builds conversation-aware LLMTestCase objects from parsed CSV conversations.

Depends on:
  - ground_truth.find_expected()
  - category_map.find_category()
  - The caller must supply CATEGORY_METRICS and call_live_bot().
"""

from deepeval.test_case import LLMTestCase

from ground_truth import find_expected
from category_map import find_category


def build_all_test_cases(conversations, CATEGORY_METRICS, call_live_bot):
    """
    Build one LLMTestCase per turn across all conversations, injecting all
    prior turns as retrieval_context so the judge is conversation-aware.

    Parameters
    ----------
    conversations : list[list[dict]]
        Output of the CSV-parsing step — a list of conversations, each a list
        of row dicts with at least "Question" and "OpenAI" keys.
    CATEGORY_METRICS : dict
        Mapping of category name → list of GEval metric objects.
    call_live_bot : callable
        Function with signature (question: str, prior_context: list) -> str.

    Returns
    -------
    list of (LLMTestCase, category_str, metrics_list) tuples
    """
    all_cases = []

    for conv_idx, turns in enumerate(conversations):
        prior_context = []   # accumulates "User: X | Assistant: Y" strings

        for turn_idx, row in enumerate(turns):
            question = str(row["Question"]).strip()
            expected = find_expected(question)
            category = find_category(question)
            metrics  = CATEGORY_METRICS[category]

            print(f"     Querying live bot  : Conv{conv_idx + 1} T{turn_idx + 1}...")
            actual = call_live_bot(question, prior_context)
            print(f"     Bot reply          : {actual[:80]}...")

            tc = LLMTestCase(
                name=(
                    f"[Conv{conv_idx + 1} T{turn_idx + 1} | {category}] "
                    f"{question[:45]}"
                ),
                input=question,
                actual_output=actual,
                expected_output=expected,
                retrieval_context=prior_context.copy() if prior_context else [],
            )
            all_cases.append((tc, category, metrics))

            ctx_note = (
                f"  ({len(prior_context)} prior turns in context)"
                if prior_context else ""
            )
            print(
                f"  OK  Conv{conv_idx + 1} T{turn_idx + 1} [{category:12}] "
                f"{question[:55]}{ctx_note}"
            )

            # Append this turn so subsequent turns can see it
            prior_context.append(
                f"User: {question[:200]} | Assistant: {actual[:300]}"
            )

    return all_cases
