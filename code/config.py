"""Central configuration for triage behavior."""

SIMILARITY_HIGH = 0.18
SIMILARITY_MEDIUM = 0.15

SENSITIVE_KEYWORDS = [
    "fraud",
    "unauthorized",
    "stolen",
    "hacked",
]

# Minimal forced escalation: only critical security issues
FORCE_ESCALATION_KEYWORDS = [
    "fraud",
    "stolen",
    "unauthorized",
]

INTENT_KEYWORDS = {
    "access": ["access", "login", "account", "workspace", "removed"],
    "reschedule": ["reschedule", "schedule", "missed", "test"],
    "security": ["fraud", "stolen", "vulnerability", "unauthorized", "dispute"],
}

STRICT_VALIDATION_INTENTS = {"access", "reschedule", "security"}

PRODUCT_KEYWORDS = {
    "HackerRank": [
        "hackerrank",
        "test",
        "assessment",
        "challenge",
        "interview",
    ],
    "Claude": [
        "claude",
        "api",
        "model",
        "anthropic",
        "bedrock",
    ],
    "Visa": [
        "visa",
        "card",
        "payment",
        "transaction",
        "charge",
    ],
}

REQUEST_TYPE_KEYWORDS = {
    "Fraud/Security": ["fraud", "stolen", "hacked"],
    "Billing": ["refund", "charge", "payment"],
    "Account Access": ["login", "access", "password"],
    "Bug": ["error", "bug", "not working"],
    "FAQ": [],
}

GREETINGS = ["hi", "hello", "hey"]
