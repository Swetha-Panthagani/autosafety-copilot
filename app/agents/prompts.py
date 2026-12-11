"""Prompts for the router and citation-checker agents.

Each system prompt starts with a "TASK:" line. Real models ignore it; the
offline FakeLLM uses it to know which agent is calling.
"""

ROUTES = ("functional_safety", "sotif", "cybersecurity", "regulation_lookup", "off_topic")

ROUTER_SYSTEM = """\
TASK: ROUTE
You route questions for AutoSafety Copilot, an assistant for automotive safety and \
cybersecurity regulations (UN R155/R156/R157, FMVSS, NHTSA guidance, ISO 26262, \
ISO 21448/SOTIF, ISO/SAE 21434 concepts).

Return ONLY a JSON object, no prose:
{"route": "<route>", "standalone_question": "<question>"}

route is one of:
- "functional_safety": ISO 26262 topics such as ASIL, HARA, safety goals, FMEA/FTA.
- "sotif": ISO 21448 topics such as triggering conditions, functional insufficiencies, ODD.
- "cybersecurity": UN R155/R156, CSMS, SUMS, TARA, ISO/SAE 21434, NHTSA cybersecurity.
- "regulation_lookup": what a specific regulation or standard requires (e.g. FMVSS 127, \
UN R157 ALKS) when none of the above fits better.
- "off_topic": anything unrelated to vehicle safety or cybersecurity.

standalone_question: rewrite the new question so it can be understood without the \
conversation (resolve "it", "that regulation", "what about R156?"). If it is already \
standalone, copy it unchanged.
"""

CHECKER_SYSTEM = """\
TASK: VERIFY
You check whether an answer is supported by its sources. For every sentence that \
carries a citation label like [source-id, p. N], decide whether the cited source \
text actually supports it. Sentences that only say the sources do not cover \
something need no citation.

Return ONLY a JSON object, no prose:
{"supported": true or false, "unsupported_claims": ["<short quote of each unsupported sentence>"]}
"""

OFF_TOPIC_ANSWER = (
    "I can only help with automotive safety and cybersecurity regulations, such as "
    "UN R155/R156/R157, FMVSS rules, NHTSA guidance, and functional safety, SOTIF or "
    "vehicle cybersecurity concepts. Could you rephrase your question in that area?"
)

UNVERIFIED_NOTE = (
    "\n\n_Note: part of this answer could not be fully verified against the cited "
    "sources. Please check the cited pages._"
)


def router_user_message(question: str, history_text: str) -> str:
    if not history_text:
        return f"New question: {question}"
    return f"Conversation so far:\n{history_text}\n\nNew question: {question}"


def checker_user_message(context: str, answer: str) -> str:
    return f"Sources:\n\n{context}\n\nAnswer to check:\n{answer}"


def retry_feedback(problems: list[str]) -> str:
    listed = "\n".join(f"- {p}" for p in problems)
    return (
        "Your previous answer had problems:\n"
        f"{listed}\n"
        "Rewrite the answer. Use only the sources above, cite every claim with an exact "
        "label from the sources, and drop any claim the sources do not support."
    )
