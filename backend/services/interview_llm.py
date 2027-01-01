"""LLM-backed Interview Generation Service (Ollama local first, configurable provider)."""

from __future__ import annotations

import json
import os
import re
import socket
import urllib.error
import urllib.request
from typing import Any

from pydantic import ValidationError

from backend.schemas.interviews import LLMInterviewOutput


class LLMUnavailableError(Exception):
    """Raised when the configured LLM provider is unreachable or misconfigured."""


class LLMTimeoutError(Exception):
    """Raised when LLM generation exceeds the configured timeout."""


class LLMGenerationError(Exception):
    """Raised when the LLM fails to return valid structured interview JSON."""


def _extract_json_text(raw: str) -> str:
    """Strip optional markdown code fences and isolate the JSON object."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        return fence.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _build_system_prompt(interview_type: str, language: str, question_count: int) -> str:
    lang_name = "français" if language == "fr" else "English"
    type_desc = {
        "hr": "RH (motivation, collaboration, adéquation culturelle, communication)",
        "technical": "Technique (compétences techniques, architecture, résolution de problèmes)",
        "mixed": "Mixte (équilibre entre questions techniques et questions RH/comportementales)",
    }[interview_type]

    return (
        "Tu es un expert en recrutement RH et technique. "
        f"Génère EXACTEMENT {question_count} questions d'entretien en {lang_name}, "
        f"de type {type_desc}.\n"
        "Règles strictes :\n"
        "1. Base-toi UNIQUEMENT sur les informations réellement présentes dans l'offre et le CV fournis.\n"
        "2. N'invente AUCUN diplôme, année d'expérience ou compétence absente du CV.\n"
        "3. Ne pose AUCUNE question discriminatoire ou portant sur des caractéristiques personnelles protégées.\n"
        "4. Chaque question doit inclure des critères d'évaluation concrets (`evaluation_criteria`).\n"
        f"5. La somme totale des questions dans toutes les catégories doit être EXACTEMENT {question_count}.\n"
        "6. Réponds UNIQUEMENT avec un objet JSON valide suivant exactement ce schéma :\n"
        '{"categories": [{"name": "Nom catégorie", "questions": [{"question": "...", "evaluation_criteria": "..."}]}]}'
    )


def _build_user_prompt(context: dict[str, Any], question_count: int) -> str:
    job_desc = (context.get("job_description") or "")[:2400]
    resume_txt = (context.get("resume_text") or "")[:2400]
    return (
        f"Offre d'emploi :\n"
        f"- ID : {context['job_id']}\n"
        f"- Poste : {context['job_title']}\n"
        f"- Entreprise : {context['company_name']}\n"
        f"- Description : {job_desc}\n\n"
        f"Profil candidat :\n"
        f"- ID : {context['candidate_id']}\n"
        f"- Catégorie : {context['category']}\n"
        f"- Extrait CV : {resume_txt}\n\n"
        f"Génère exactement {question_count} questions réparties en catégories pertinentes."
    )


class InterviewLLMService:
    """Configurable LLM client for generating structured HR interview guides."""

    def __init__(self) -> None:
        self.provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
        self.ollama_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.model_name = os.getenv("LLM_MODEL", "llama3.1:8b").strip()
        self.timeout_seconds = int(os.getenv("LLM_TIMEOUT_SECONDS", "300"))
        self.num_ctx = int(os.getenv("LLM_NUM_CTX", "2048"))
        self.num_thread = int(os.getenv("LLM_NUM_THREAD", "6"))
        self.num_predict = int(os.getenv("INTERVIEW_NUM_PREDICT", "512"))
        self.keep_alive = os.getenv("LLM_KEEP_ALIVE", "15m")
        self.api_base_url = os.getenv("LLM_API_BASE_URL", "").rstrip("/")
        self.api_key = os.getenv("LLM_API_KEY", "")

    def check_health(self) -> dict[str, str]:
        """Check whether the configured LLM provider is reachable without exposing secrets."""
        if self.provider == "ollama":
            try:
                req = urllib.request.Request(f"{self.ollama_url}/api/tags", method="GET")
                with urllib.request.urlopen(req, timeout=4) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name", "") for m in payload.get("models", [])]
                if self.model_name in models or any(m.startswith(self.model_name) for m in models):
                    return {
                        "status": "available",
                        "provider": "ollama",
                        "model_name": self.model_name,
                        "detail": f"Ollama actif et modèle '{self.model_name}' prêt.",
                    }
                return {
                    "status": "unavailable",
                    "provider": "ollama",
                    "model_name": self.model_name,
                    "detail": (
                        f"Ollama est actif mais le modèle '{self.model_name}' n'est pas installé. "
                        f"Exécutez : ollama pull {self.model_name}"
                    ),
                }
            except Exception:
                return {
                    "status": "unavailable",
                    "provider": "ollama",
                    "model_name": self.model_name,
                    "detail": "Ollama est inaccessible sur le port configuré.",
                }

        if self.provider == "openai_compatible":
            if not self.api_base_url or not self.api_key:
                return {
                    "status": "unavailable",
                    "provider": "openai_compatible",
                    "model_name": self.model_name,
                    "detail": "Fournisseur API non configuré (LLM_API_BASE_URL / LLM_API_KEY manquants).",
                }
            return {
                "status": "available",
                "provider": "openai_compatible",
                "model_name": self.model_name,
                "detail": "Fournisseur API externe configuré.",
            }

        return {
            "status": "unavailable",
            "provider": self.provider,
            "model_name": self.model_name,
            "detail": f"Fournisseur LLM inconnu : {self.provider}",
        }

    def _call_provider(self, messages: list[dict[str, str]]) -> str:
        if self.provider == "ollama":
            body = json.dumps(
                {
                    "model": self.model_name,
                    "messages": messages,
                    "format": "json",
                    "stream": False,
                    "keep_alive": self.keep_alive,
                    "options": {
                        "temperature": 0.3,
                        "num_ctx": self.num_ctx,
                        "num_thread": self.num_thread,
                        "num_predict": self.num_predict,
                    },
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{self.ollama_url}/api/chat",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data.get("message", {}).get("content", "")
            except (TimeoutError, socket.timeout) as exc:
                raise LLMTimeoutError("La génération LLM a dépassé le délai maximal autorisé.") from exc
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    raise LLMUnavailableError(
                        f"Modèle '{self.model_name}' introuvable dans Ollama."
                    ) from exc
                raise LLMUnavailableError(f"Erreur HTTP Ollama ({exc.code}).") from exc
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                    raise LLMTimeoutError("La génération LLM a dépassé le délai maximal autorisé.") from exc
                raise LLMUnavailableError("Impossible de joindre le service Ollama local.") from exc

        if self.provider == "openai_compatible":
            if not self.api_base_url or not self.api_key:
                raise LLMUnavailableError("Fournisseur API externe non configuré.")
            body = json.dumps(
                {
                    "model": self.model_name,
                    "messages": messages,
                    "response_format": {"type": "json_object"},
                    "temperature": 0.3,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{self.api_base_url}/chat/completions",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
            except (TimeoutError, socket.timeout) as exc:
                raise LLMTimeoutError("La génération LLM a dépassé le délai maximal autorisé.") from exc
            except Exception as exc:
                raise LLMUnavailableError("Fournisseur API externe indisponible.") from exc

        raise LLMUnavailableError(f"Fournisseur LLM non supporté : {self.provider}")

    def _parse_and_validate(self, raw: str, expected_count: int) -> LLMInterviewOutput:
        json_text = _extract_json_text(raw)
        data = json.loads(json_text)
        parsed = LLMInterviewOutput.model_validate(data)
        actual = parsed.total_questions()
        if actual != expected_count:
            raise ValueError(
                f"Nombre de questions invalide : attendu {expected_count}, reçu {actual}."
            )
        return parsed

    def generate_interview(
        self,
        *,
        context: dict[str, Any],
        interview_type: str,
        language: str,
        question_count: int,
    ) -> dict[str, Any]:
        """Generate and validate a structured interview guide from real job + candidate context."""
        system_prompt = _build_system_prompt(interview_type, language, question_count)
        user_prompt = _build_user_prompt(context, question_count)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        raw_output = self._call_provider(messages)
        try:
            validated = self._parse_and_validate(raw_output, question_count)
        except (json.JSONDecodeError, ValidationError, ValueError) as first_err:
            # Controlled single repair attempt
            repair_messages = [
                *messages,
                {"role": "assistant", "content": raw_output},
                {
                    "role": "user",
                    "content": (
                        f"Ta réponse précédente est invalide ({first_err}). "
                        f"Corrige le JSON pour qu'il soit strictement valide et contienne EXACTEMENT "
                        f"{question_count} questions au total, avec `question` et `evaluation_criteria`."
                    ),
                },
            ]
            repaired_raw = self._call_provider(repair_messages)
            try:
                validated = self._parse_and_validate(repaired_raw, question_count)
            except (json.JSONDecodeError, ValidationError, ValueError) as second_err:
                raise LLMGenerationError(
                    f"Sortie LLM invalide après tentative de correction : {second_err}"
                ) from second_err

        return {
            "model_name": self.model_name,
            "categories": [cat.model_dump() for cat in validated.categories],
        }
