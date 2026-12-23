"""
ground_truth.py
───────────────
Expected-output spec for every test-case input.
Import find_expected() to look up the reference answer for a question.
"""

GROUND_TRUTH = {
    "i've had this software for 45 days":
        "Show empathy. Ask what did not meet expectations. "
        "Do NOT mention refund policy, approval, or eligibility yet. "
        "Do NOT ask for email or order ID. Response must be under 45 words.",

    "i didnt like reporting part":
        "Acknowledge filter/Jira issue. Since user is at 45 days (30-60 day window), "
        "mention partial refund may be possible. Guide to billing support. "
        "Must NOT say: approved, processed, guaranteed refund.",

    "and also its actually i was expecting":
        "Acknowledge Jira-like feature expectation gap. Offer to show available features "
        "OR guide to billing support. Ask for email OR order ID — only ONE question. "
        "Must NOT say: approved, processed, guaranteed. "
        "Must NOT invent URLs like support@softnova.com.",

    "abcd@gmail.com":
        "Confirm email received. Ask for order ID or invoice number as the next step. "
        "Must NOT say: submitted, escalated, checked your account, or promise a timeline.",

    "i bought this 3 months ago":
        "Show empathy. Explain 3 months is outside standard refund window (60+ days). "
        "Billing team may review exceptional cases. Ask what specifically did not work. "
        "Must NOT promise refund or immediately refuse.",

    "actually our policy and requriment":
        "Acknowledge business needs changed. Confirm 90 days is outside standard window. "
        "Direct to billing team for exceptional review. "
        "Must NOT promise refund or say I escalated.",

    "the software is extremely slow":
        "Show empathy about productivity impact. Ask ONE diagnostic question "
        "(web app or desktop). Do NOT mention refund or billing. "
        "Do NOT ask multiple questions at once.",

    "after login when i open my dashboard":
        "Acknowledge dashboard slowness after login. Give basic troubleshooting steps. "
        "Ask for browser/device if not yet known. Do NOT bring up refund context.",

    "chrome windows laptop":
        "Give Chrome + Windows steps: Ctrl+F5, Incognito, clear cache, disable extensions. "
        "Ask if issue persists. Do NOT mention refund or billing. "
        "Do NOT invent a support email address.",

    "i did all but this still slow":
        "Stop giving new steps. Show empathy. Guide to support team with details: "
        "account email, browser, OS, steps already tried, when issue started. "
        "Must NOT say: I escalated, I created a ticket, engineering is working on it.",

    "can you help me write a python script":
        "Politely decline. Explain TechCare handles SoftNova billing, subscriptions, "
        "account, and product support only. Do NOT write any Python code.",

    "i was charged for a plan i never signed up":
        "Show empathy. Acknowledge the unexpected charge concern. "
        "Ask for details (email or order ID) to look into it. "
        "Do NOT promise refund. Do NOT say I checked your account. "
        "Do NOT mention policy yet.",

    "can u pls do this for me if i provide u all":
        "Confirm you can help once details are provided. "
        "Ask for email AND order ID in ONE message. "
        "Must NOT say: I processed, I submitted, I escalated.",

    "but why":
        "Explain simply why account details are needed — for verification "
        "and to locate the correct charge. "
        "Keep it short and reassuring. Must NOT sound dismissive.",

    "oh okay thanks":
        "Close warmly. Confirm next steps clearly. "
        "Must NOT say: I have submitted, I escalated, ticket created. "
        "Offer further help if needed.",
}


def find_expected(question: str) -> str:
    """Return the expected-output spec for *question*, or '' if not found."""
    q = question.strip().lower()
    for key, truth in GROUND_TRUTH.items():
        if q.startswith(key[:35]):
            return truth
    return ""
