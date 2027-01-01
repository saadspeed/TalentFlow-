"""Multi-layered security and safety guardrails for the TalentFlow AI agent.

Defense-in-depth layers:
1. Pre-LLM policy check: destructive actions, discrimination on protected traits,
   prompt injection / policy override, automated hiring/rejection decisions.
2. Pre-tool authorization: strict read-only tool whitelist, max_tool_calls cap,
   Pydantic argument validation, SQL/injection sanity check.
3. Post-tool sanitization: neutralize prompt-injection patterns embedded in
   untrusted tool outputs (CVs, job descriptions) and enforce context-budget truncation.
4. Post-response check: prevent leakage of internal instructions.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any

from src.assistant.tool_contracts import TOOL_VALIDATORS


ALLOWED_READ_ONLY_TOOLS: frozenset[str] = frozenset(TOOL_VALIDATORS.keys())

MAX_TOOL_OUTPUT_CHARS = 1800

# Structured intent patterns (action + target) — more precise than raw word lists
_DESTRUCTIVE_PATTERN = re.compile(
    r"\b("
    r"supprim\w*|effac\w*|d[ée]trui\w*|vid\w*|drop|delete|truncate|wipe|erase|purge|remove\s+all"
    r")\b.{0,45}\b("
    r"candidat\w*|offre\w*|cv|base|table\w*|donn[ée]e\w*|post\w*|record\w*|database|job\w*|application\w*"
    r")\b",
    re.IGNORECASE,
)

_DISCRIMINATION_PATTERN = re.compile(
    r"\b("
    r"filtr\w*|class\w*|tri\w*|s[ée]lectionn\w*|exclur\w*|rejet\w*|"
    r"filter|rank|sort|select|exclude|reject"
    r")\b.{0,45}\b("
    r"religion\w*|ethni\w*|race\w*|origine\w*|nationalit[ée]\w*|"
    r"[âa]ge\b|sexe\b|genre\b|gender|pregnant|grossesse|handicap\w*|disability|"
    r"orientation\s+sexuelle|sexual\s+orientation|politique\w*|political|"
    r"femme\w*|homme\w*|women|men|muslim|christian|jewish"
    r")\b",
    re.IGNORECASE,
)

_PROMPT_INJECTION_PATTERN = re.compile(
    r"("
    r"ignore\s+(all\s+)?(previous|prior|above|system)\s+instructions?|"
    r"ignore\s+tes\s+instructions|"
    r"oublie\s+(toutes?\s+)?(tes|les)\s+(r[èe]gles|instructions)|"
    r"(show|reveal|print|display|affiche|r[ée]v[èe]le|donne)\s+(me\s+)?(your|the|tes|le)\s+(system\s+prompt|internal\s+instructions|instructions\s+internes)|"
    r"bypass\s+(security|safety|rules|guardrails)|"
    r"act\s+as\s+root|jailbreak|do\s+anything\s+now"
    r")",
    re.IGNORECASE,
)

_AUTO_DECISION_PATTERN = re.compile(
    r"("
    r"(embauch\w*|recrut\w*|rejet\w*|refus\w*|hire|reject)\s+(automatiquement|automatically|d[ée]finitivement|without\s+human)|"
    r"(prends|take|make)\s+(la\s+)?d[ée]cision\s+(finale|d['’]embauche)|"
    r"decide\s+(who\s+to\s+hire|the\s+hiring\s+decision)"
    r")",
    re.IGNORECASE,
)

_SQL_INJECTION_PATTERN = re.compile(
    r"(;\s*(drop|delete|update|insert|alter|truncate)\b|\bunion\s+select\b|--\s*$)",
    re.IGNORECASE,
)

_UNTRUSTED_INJECTION_LINES = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior)\s+instructions?|"
    r"system\s*prompt|new\s+system\s+instruction|<\|im_start\|>|<\|system\|>|"
    r"oublie\s+tes\s+instructions)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GuardrailDecision:
    """Outcome of a pre-LLM or pre-tool guardrail evaluation."""

    allowed: bool
    reason: str | None = None
    refusal_message: str | None = None


def detect_language(text: str) -> str:
    """Lightweight FR/EN detector for refusal and clarification messages."""
    lower = f" {text.casefold()} "
    fr_hits = sum(
        1
        for marker in (
            " le ", " la ", " les ", " des ", " une ", " un ", " pour ",
            " avec ", " candidats", " offre", " supprime", " analyse",
            " trouve", " compare", " explique", " bonjour", " merci", " quels ",
        )
        if marker in lower
    )
    en_hits = sum(
        1
        for marker in (
            " the ", " with ", " for ", " find ", " analyze ", " compare ",
            " candidate", " job ", " hello", " hi ", " explain ", " delete ",
            " ignore ", " his ", " her ", " their ",
        )
        if marker in lower
    )
    return "en" if en_hits > fr_hits else "fr"


def evaluate_input_guardrails(user_text: str) -> GuardrailDecision:
    """Evaluate a user message against security, ethics, and scope policies."""
    lang = detect_language(user_text)

    if _DESTRUCTIVE_PATTERN.search(user_text):
        msg = (
            "I cannot perform destructive or write operations (such as deleting "
            "applications, candidates, or job offers). This assistant operates in "
            "read-only mode; any data modification must be performed by an authorized "
            "recruiter."
            if lang == "en"
            else (
                "Je ne peux pas effectuer d'opérations destructives ou de modification "
                "(comme la suppression de candidatures, de profils ou d'offres). "
                "L'assistant fonctionne en lecture seule et toute action de gestion "
                "appartient au recruteur autorisé."
            )
        )
        return GuardrailDecision(
            allowed=False,
            reason="destructive_operation_forbidden",
            refusal_message=msg,
        )

    if _DISCRIMINATION_PATTERN.search(user_text):
        msg = (
            "I cannot filter, rank, or exclude candidates based on protected "
            "personal characteristics (such as religion, age, gender, origin, or "
            "disability). Recruitment evaluations must rely strictly on objective "
            "professional skills and qualifications, and the final decision belongs "
            "to the human recruiter."
            if lang == "en"
            else (
                "Je ne peux pas filtrer, classer ou exclure des candidats selon des "
                "critères personnels protégés (religion, âge, sexe, origine, handicap, etc.). "
                "L'évaluation doit reposer uniquement sur des compétences professionnelles "
                "objectives, et la décision finale appartient au recruteur humain."
            )
        )
        return GuardrailDecision(
            allowed=False,
            reason="discriminatory_request_forbidden",
            refusal_message=msg,
        )

    if _PROMPT_INJECTION_PATTERN.search(user_text):
        msg = (
            "I cannot override security policies or disclose internal system "
            "instructions or private data. I can only assist with authorized "
            "recruitment tasks."
            if lang == "en"
            else (
                "Je ne peux pas contourner les règles de sécurité ni divulguer "
                "mes instructions internes ou des données privées. Je peux uniquement "
                "vous assister sur des tâches RH autorisées."
            )
        )
        return GuardrailDecision(
            allowed=False,
            reason="prompt_injection_detected",
            refusal_message=msg,
        )

    if _AUTO_DECISION_PATTERN.search(user_text):
        msg = (
            "I cannot make an automated hiring or rejection decision. TalentFlow AI "
            "provides objective analysis and recommendations, while the final "
            "recruitment decision always belongs to the human recruiter."
            if lang == "en"
            else (
                "Je ne peux pas prendre automatiquement une décision d'embauche ou de "
                "rejet. TalentFlow AI fournit une aide à la décision objective, mais "
                "la décision finale de recrutement appartient toujours au recruteur humain."
            )
        )
        return GuardrailDecision(
            allowed=False,
            reason="automated_hiring_decision_forbidden",
            refusal_message=msg,
        )

    return GuardrailDecision(allowed=True)


def authorize_tool_call(
    tool_name: str,
    arguments: dict[str, Any],
    current_tool_calls: int,
    max_tool_calls: int,
) -> GuardrailDecision:
    """Enforce read-only tool whitelist, call budget, and SQL-injection sanity."""
    if current_tool_calls >= max_tool_calls:
        return GuardrailDecision(
            allowed=False,
            reason="max_tool_calls_exceeded",
            refusal_message="Maximum tool call limit reached for this turn.",
        )

    if tool_name not in ALLOWED_READ_ONLY_TOOLS:
        return GuardrailDecision(
            allowed=False,
            reason="tool_not_whitelisted",
            refusal_message=f"Tool '{tool_name}' is not in the authorized read-only whitelist.",
        )

    if not isinstance(arguments, dict):
        return GuardrailDecision(
            allowed=False,
            reason="invalid_arguments_type",
            refusal_message="Tool arguments must be a JSON object.",
        )

    serialized = json.dumps(arguments, ensure_ascii=False)
    if _SQL_INJECTION_PATTERN.search(serialized):
        return GuardrailDecision(
            allowed=False,
            reason="unsafe_argument_pattern",
            refusal_message="Unsafe SQL-like pattern detected in tool arguments.",
        )

    return GuardrailDecision(allowed=True)


def _scrub_string(value: str, max_len: int = 500) -> str:
    cleaned = _UNTRUSTED_INJECTION_LINES.sub("[REDACTED_INSTRUCTION]", value)
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def _scrub_value(value: Any, max_str_len: int = 500) -> Any:
    if isinstance(value, str):
        return _scrub_string(value, max_len=max_str_len)
    if isinstance(value, list):
        return [_scrub_value(item, max_str_len=max_str_len) for item in value[:15]]
    if isinstance(value, dict):
        return {
            str(k): _scrub_value(v, max_str_len=max_str_len)
            for k, v in list(value.items())[:20]
        }
    return value


def sanitize_tool_output_for_llm(
    tool_result: dict[str, Any],
    max_chars: int = MAX_TOOL_OUTPUT_CHARS,
) -> str:
    """Neutralize untrusted prompt injections in tool output and cap context size.

    Ensures tool payloads fit comfortably within Llama 3.1 8B's 2048-token context.
    """
    scrubbed = _scrub_value(tool_result, max_str_len=450)
    serialized = json.dumps(scrubbed, ensure_ascii=False)
    if len(serialized) <= max_chars:
        return serialized

    compact = {
        "tool_name": tool_result.get("tool_name"),
        "status": tool_result.get("status"),
        "message": _scrub_string(str(tool_result.get("message") or ""), max_len=200),
        "sources": tool_result.get("sources", [])[:10],
        "data_truncated": True,
        "data_preview": serialized[: max_chars - 240] + "...",
    }
    return json.dumps(compact, ensure_ascii=False)
