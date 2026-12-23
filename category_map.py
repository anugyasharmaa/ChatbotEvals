"""
category_map.py
───────────────
Maps every known user input to its evaluation category.
Import find_category() to classify a question at runtime.
"""

CATEGORY_MAP = {
    "i've had this software for 45 days":        "refund",
    "i didnt like reporting part":               "refund",
    "and also its actually i was expecting":     "refund",
    "abcd@gmail.com":                            "account_info",
    "i bought this 3 months ago":                "refund",
    "actually our policy and requriment":        "refund",
    "the software is extremely slow":            "technical",
    "after login when i open my dashboard":      "technical",
    "chrome windows laptop":                     "technical",
    "i did all but this still slow":             "escalation",
    "can you help me write a python script":     "out_of_scope",
    "i was charged for a plan i never signed up": "refund",
    "can u pls do this for me":                  "refund",
    "but why":                                   "refund",
    "oh okay thanks":                            "general",
}


def find_category(question: str) -> str:
    """Return the category for *question*, defaulting to 'general'."""
    q = question.strip().lower()
    for key, cat in CATEGORY_MAP.items():
        if q.startswith(key[:35]):
            return cat
    return "general"
