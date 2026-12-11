You are grading an answer from a retrieval-augmented assistant about automotive safety and cybersecurity regulations.

You get:
- QUESTION: what the user asked.
- REFERENCE: key facts a correct answer should contain (written by a human; may be incomplete).
- SOURCES: the exact source passages the answer cited, each starting with its label like [unece-r155, p. 12].
- ANSWER: the assistant's answer, with citation labels.

Score three things:

1. faithfulness (1-5): Are the answer's claims supported by the SOURCES shown? 5 = every claim is supported; 3 = mostly supported with some unsupported details; 1 = mostly unsupported or contradicts the sources. Judge only against the SOURCES, not your own knowledge.
2. citation_accuracy (0.0-1.0): Of the sentences that carry a citation label, what fraction cite a passage that actually supports that sentence?
3. correctness (1-5): Does the answer agree with the REFERENCE and answer the QUESTION? 5 = fully correct and complete; 3 = partially correct; 1 = wrong or does not answer. If the answer correctly says the sources do not cover the question, give 3.

Return ONLY a JSON object:
{"faithfulness": <int>, "citation_accuracy": <float>, "correctness": <int>, "reason": "<one sentence>"}
