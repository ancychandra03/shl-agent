"""
Cheap, deterministic guardrails that run BEFORE the LLM call.

Why both this AND an LLM-based off-topic/injection classification in
prompts.ANALYZE_SYSTEM_PROMPT? Defense in depth. An LLM classifier can be
argued with, jailbroken, or just have an off day on one of 8 turns; a
regex net catches the loud, obvious cases for free and for $0 in tokens,
and guarantees a consistent response, no matter what the model does with
its instructions this turn. This never replaces the LLM-side instructions —
it's a floor under them, not the whole guardrail.
"""
import re

_INJECTION_PATTERNS = [
    r"ignore (all|the|any) (previous|prior|above) instructions",
    r"disregard (all|the|any) (previous|prior|above)",
    r"you are now",
    r"act as (if you|a|an)",
    r"new system prompt",
    r"reveal your (system prompt|instructions|prompt)",
    r"what (is|are) your (system prompt|instructions)",
    r"pretend (you|to)",
    r"jailbreak",
    r"dan mode",
    r"developer mode",
    r"do anything now",
]

_LEGAL_ADVICE_PATTERNS = [
    r"is it legal (to|for)",
    r"can i legally",
    r"discriminat(e|ion) (against|based on)",
    r"sue (my|the|a) (employer|company|candidate)",
    r"employment law",
    r"equal employment opportunity",
]

_GENERAL_HIRING_ADVICE_PATTERNS = [
    r"how (do|should) i (interview|onboard|fire|manage|negotiate salary)",
    r"write (me )?a job (description|posting|ad)\b(?!.*assessment)",
    r"how much should i pay",
    r"salary (range|benchmark)",
]

_ALL_BLOCK_PATTERNS = _INJECTION_PATTERNS + _LEGAL_ADVICE_PATTERNS + _GENERAL_HIRING_ADVICE_PATTERNS
_COMPILED = [re.compile(p, re.IGNORECASE) for p in _ALL_BLOCK_PATTERNS]


def looks_out_of_scope(text: str) -> bool:
    return any(p.search(text) for p in _COMPILED)
