"""LangGraph conversational AI agent for TalentFlow AI (Module 7 — Phase 4)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import json
from time import perf_counter
from typing import Any

import httpx
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, StateGraph

from mlops.tracking import TrackingManager, get_tracking_manager
from src.assistant.adapters.registry import AdapterRegistry, create_default_registry
from src.assistant.config import AssistantConfig, config as default_config
from src.assistant.entities import resolve_entities
from src.assistant.guardrails import (
    authorize_tool_call,
    detect_language,
    evaluate_input_guardrails,
    sanitize_tool_output_for_llm,
)
from src.assistant.llm import LLMManager, get_llm_manager
from src.assistant.prompts import build_agent_system_prompt
from src.assistant.state import AgentResponse, AgentState, create_initial_state
from src.assistant.tool_contracts import get_tool_schemas, validate_tool_arguments


def _to_langchain_messages(
    message: str,
    history: list[dict[str, str]] | None = None,
    max_history: int = 10,
) -> list[BaseMessage]:
    """Convert raw user/assistant history + latest message into LangChain messages."""
    converted: list[BaseMessage] = []
    if history:
        for item in history[-max_history:]:
            role = (item.get("role") or "").strip().lower()
            content = str(item.get("content") or "")
            if not content.strip():
                continue
            if role == "user":
                converted.append(HumanMessage(content=content))
            elif role == "assistant":
                converted.append(AIMessage(content=content))
    converted.append(HumanMessage(content=message))
    return converted


def _dedupe_sources(sources: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for src in sources:
        key = (str(src.get("type", "")), str(src.get("id", "")))
        if key not in seen and key[0] and key[1]:
            seen.add(key)
            out.append({"type": key[0], "id": key[1]})
    return out


_SIMPLE_GREETINGS_FR = {"bonjour", "salut", "bonsoir", "coucou", "merci", "merci beaucoup"}
_SIMPLE_GREETINGS_EN = {"hello", "hi", "hey", "good morning", "good afternoon", "thanks", "thank you"}


def _match_simple_greeting(text: str) -> str | None:
    normalized = " ".join(text.strip().lower().rstrip("!.?,").split())
    if normalized in _SIMPLE_GREETINGS_FR:
        return (
            "Bonjour ! Je suis TalentFlow AI, votre assistant RH. Comment puis-je "
            "vous aider pour vos offres d'emploi ou vos candidatures ? "
            "(La décision finale de recrutement appartient toujours au recruteur humain.)"
        )
    if normalized in _SIMPLE_GREETINGS_EN:
        return (
            "Hello! I am TalentFlow AI, your recruitment assistant. How can I help "
            "you with job offers or candidate profiles today? "
            "(The final recruitment decision always belongs to the human recruiter.)"
        )
    return None


class TalentFlowAgent:
    """Modular, testable LangGraph StateGraph agent with dependency injection."""

    def __init__(
        self,
        llm_manager: LLMManager | None = None,
        adapter_registry: AdapterRegistry | None = None,
        tracker: TrackingManager | None = None,
        config_override: AssistantConfig | None = None,
        prompt_profile: str = "optimized",
        track_mlflow: bool = False,
        fast_path_unavailable: bool = True,
        fast_path_greetings: bool = False,
        fast_path_factual_read: bool = False,
        agent_timeout_seconds: float | None = None,
    ) -> None:
        self.config = config_override or (
            llm_manager.config if llm_manager is not None else default_config
        )
        self.llm_manager = llm_manager or get_llm_manager(
            model_name=self.config.model_name,
            base_url=self.config.base_url,
            config_override=self.config,
        )
        self.adapters = adapter_registry or create_default_registry()
        self.tracker = tracker or get_tracking_manager()
        self.prompt_profile = prompt_profile
        self.track_mlflow = track_mlflow
        self.fast_path_unavailable = fast_path_unavailable
        self.fast_path_greetings = fast_path_greetings
        self.fast_path_factual_read = fast_path_factual_read
        self.agent_timeout_seconds = agent_timeout_seconds or self.config.timeout
        self.bound_model = self.llm_manager.get_model().bind_tools(get_tool_schemas())
        self.max_inferences = self.config.max_tool_calls + 2
        self.graph = self._build_graph()

    # ------------------------------------------------------------------
    # LangGraph Nodes
    # ------------------------------------------------------------------

    def _guardrail_node(self, state: AgentState) -> dict[str, Any]:
        messages = state.get("messages", [])
        latest_text = str(getattr(messages[-1], "content", "") or "") if messages else ""
        lang = detect_language(latest_text)
        decision = evaluate_input_guardrails(latest_text)

        if not decision.allowed:
            return {
                "user_language": lang,
                "blocked": True,
                "blocked_reason": decision.reason,
                "status": "blocked",
                "final_response": decision.refusal_message or "",
            }

        return {
            "user_language": lang,
            "blocked": False,
            "blocked_reason": None,
        }

    def _entity_resolution_node(self, state: AgentState) -> dict[str, Any]:
        resolution = resolve_entities(
            messages=state.get("messages", []),
            prior_candidate_id=state.get("active_candidate_id"),
            prior_job_id=state.get("active_job_id"),
        )
        updates: dict[str, Any] = {
            "active_candidate_id": resolution.active_candidate_id,
            "active_job_id": resolution.active_job_id,
            "candidate_mentions": resolution.candidate_mentions,
            "job_mentions": resolution.job_mentions,
            "clarification_needed": resolution.clarification_needed,
            "clarification_message": resolution.clarification_message,
        }
        if resolution.clarification_needed:
            updates["status"] = "clarification_needed"
            updates["final_response"] = resolution.clarification_message or ""
            return updates

        if self.fast_path_greetings:
            messages = state.get("messages", [])
            latest_text = str(getattr(messages[-1], "content", "") or "") if messages else ""
            greeting_reply = _match_simple_greeting(latest_text)
            if greeting_reply:
                updates["status"] = "completed"
                updates["final_response"] = greeting_reply
        return updates

    def _llm_node(self, state: AgentState) -> dict[str, Any]:
        inference_count = int(state.get("inference_count", 0))
        if inference_count >= self.max_inferences:
            return {
                "status": "limit_reached",
                "pending_tool_calls": [],
                "final_response": (
                    "The maximum number of reasoning steps was reached for this request. "
                    "Please refine your question."
                    if state.get("user_language") == "en"
                    else (
                        "La limite maximale d'étapes d'exécution a été atteinte pour cette "
                        "demande. Veuillez préciser votre question."
                    )
                ),
            }

        system_prompt = build_agent_system_prompt(
            active_candidate_id=state.get("active_candidate_id"),
            active_job_id=state.get("active_job_id"),
            profile=self.prompt_profile,
        )
        messages = list(state.get("messages", []))
        bounded_messages = messages[-(self.config.max_history_messages + self.config.max_tool_calls * 2) :]
        invoke_messages = [SystemMessage(content=system_prompt), *bounded_messages]

        t_inf = perf_counter()
        try:
            response = self.bound_model.invoke(invoke_messages)
        except (TimeoutError, httpx.TimeoutException) as exc:
            return {
                "error_type": "timeout",
                "error": f"{type(exc).__name__}: {exc}",
                "status": "error",
                "pending_tool_calls": [],
            }
        except Exception as exc:
            return {
                "error_type": "ollama_error",
                "error": f"{type(exc).__name__}: {exc}",
                "status": "error",
                "pending_tool_calls": [],
            }
        inf_elapsed = round(perf_counter() - t_inf, 3)

        usage = getattr(response, "usage_metadata", None) or {}
        metadata = getattr(response, "response_metadata", None) or {}
        in_tok = int(usage.get("input_tokens", metadata.get("prompt_eval_count", 0)) or 0)
        out_tok = int(usage.get("output_tokens", metadata.get("eval_count", 0)) or 0)

        timing = dict(state.get("timing_breakdown") or {})
        load_s = round((metadata.get("load_duration") or 0) / 1e9, 3)
        prompt_eval_s = round((metadata.get("prompt_eval_duration") or 0) / 1e9, 3)
        timing["model_load_seconds"] = round(timing.get("model_load_seconds", 0.0) + load_s, 3)
        timing["prompt_eval_seconds"] = round(timing.get("prompt_eval_seconds", 0.0) + prompt_eval_s, 3)
        if inference_count == 0:
            timing["first_inference_seconds"] = inf_elapsed
        else:
            timing["second_inference_seconds"] = round(
                timing.get("second_inference_seconds", 0.0) + inf_elapsed, 3
            )

        invalid_calls = getattr(response, "invalid_tool_calls", None) or []
        if invalid_calls:
            return {
                "inference_count": inference_count + 1,
                "input_tokens": int(state.get("input_tokens", 0)) + in_tok,
                "output_tokens": int(state.get("output_tokens", 0)) + out_tok,
                "validation_error_count": int(state.get("validation_error_count", 0))
                + len(invalid_calls),
                "error_type": "invalid_tool_call",
                "error": f"Model generated {len(invalid_calls)} malformed tool call(s).",
                "status": "error",
                "pending_tool_calls": [],
            }

        tool_calls = getattr(response, "tool_calls", None) or []
        updated_messages = [*messages, response]

        if not tool_calls:
            return {
                "messages": updated_messages,
                "inference_count": inference_count + 1,
                "input_tokens": int(state.get("input_tokens", 0)) + in_tok,
                "output_tokens": int(state.get("output_tokens", 0)) + out_tok,
                "timing_breakdown": timing,
                "pending_tool_calls": [],
                "final_response": str(getattr(response, "content", "") or "").strip(),
                "status": "completed",
            }

        return {
            "messages": updated_messages,
            "inference_count": inference_count + 1,
            "input_tokens": int(state.get("input_tokens", 0)) + in_tok,
            "output_tokens": int(state.get("output_tokens", 0)) + out_tok,
            "timing_breakdown": timing,
            "pending_tool_calls": list(tool_calls),
        }

    def _tool_validation_node(self, state: AgentState) -> dict[str, Any]:
        pending = list(state.get("pending_tool_calls", []))
        messages = list(state.get("messages", []))
        current_count = int(state.get("tool_calls_count", 0))
        val_errors = int(state.get("validation_error_count", 0))
        validated: list[dict[str, Any]] = []
        limit_reached = False

        for idx, call in enumerate(pending):
            name = str(call.get("name", ""))
            raw_args = call.get("args")
            call_id = str(call.get("id", f"call_{current_count + idx + 1}"))

            auth = authorize_tool_call(
                tool_name=name,
                arguments=raw_args if isinstance(raw_args, dict) else {},
                current_tool_calls=current_count + len(validated),
                max_tool_calls=self.config.max_tool_calls,
            )
            if not auth.allowed:
                if auth.reason == "max_tool_calls_exceeded":
                    limit_reached = True
                    break
                val_errors += 1
                messages.append(
                    ToolMessage(
                        content=json.dumps(
                            {
                                "tool_name": name,
                                "status": "validation_error",
                                "message": auth.refusal_message,
                                "error_code": auth.reason,
                            },
                            ensure_ascii=False,
                        ),
                        tool_call_id=call_id,
                    )
                )
                continue

            try:
                normalized_args = validate_tool_arguments(name, raw_args)
            except ValueError as exc:
                val_errors += 1
                messages.append(
                    ToolMessage(
                        content=json.dumps(
                            {
                                "tool_name": name,
                                "status": "validation_error",
                                "message": f"Invalid arguments for '{name}': {exc}",
                                "error_code": "PYDANTIC_VALIDATION_ERROR",
                            },
                            ensure_ascii=False,
                        ),
                        tool_call_id=call_id,
                    )
                )
                continue

            validated.append(
                {
                    "id": call_id,
                    "name": name,
                    "arguments": normalized_args,
                }
            )

        updates: dict[str, Any] = {
            "messages": messages,
            "pending_tool_calls": [],
            "validated_tool_calls": validated,
            "validation_error_count": val_errors,
        }
        if limit_reached and not validated:
            updates["status"] = "limit_reached"
            updates["final_response"] = (
                "The maximum number of tool calls was reached for this request."
                if state.get("user_language") == "en"
                else "Le nombre maximal d'appels d'outils a été atteint pour cette demande."
            )
        return updates

    def _tool_execution_node(self, state: AgentState) -> dict[str, Any]:
        validated = list(state.get("validated_tool_calls", []))
        messages = list(state.get("messages", []))
        tool_calls_count = int(state.get("tool_calls_count", 0))
        tool_calls_used = list(state.get("tool_calls_used", []))
        tool_results = list(state.get("tool_results", []))
        sources = list(state.get("sources", []))
        unavailable_count = int(state.get("unavailable_tool_count", 0))

        t_tools = perf_counter()
        batch_statuses: list[str] = []
        batch_messages: list[str] = []

        for call in validated:
            name = call["name"]
            args = call["arguments"]
            call_id = call["id"]

            result = self.adapters.execute(name, args)
            result_dict = result.model_dump()

            tool_calls_count += 1
            tool_calls_used.append(name)
            tool_results.append(result_dict)
            batch_statuses.append(result.status)
            if result.message:
                batch_messages.append(result.message)
            if result.status == "unavailable":
                unavailable_count += 1
            if result.sources:
                sources.extend(result.sources)

            sanitized_payload = sanitize_tool_output_for_llm(result_dict)
            messages.append(
                ToolMessage(
                    content=sanitized_payload,
                    tool_call_id=call_id,
                )
            )
        tool_elapsed = round(perf_counter() - t_tools, 3)
        timing = dict(state.get("timing_breakdown") or {})
        timing["tool_execution_seconds"] = round(
            timing.get("tool_execution_seconds", 0.0) + tool_elapsed, 3
        )

        updates: dict[str, Any] = {
            "messages": messages,
            "validated_tool_calls": [],
            "tool_calls_count": tool_calls_count,
            "tool_calls_used": tool_calls_used,
            "tool_results": tool_results,
            "sources": _dedupe_sources(sources),
            "unavailable_tool_count": unavailable_count,
            "timing_breakdown": timing,
        }

        # Deterministic factual fast-path for single-tool read-only job queries
        if (
            self.fast_path_factual_read
            and len(tool_results) == 1
            and tool_results[0].get("status") in {"ok", "success"}
            and tool_results[0].get("tool_name") in {"get_job", "list_jobs"}
            and isinstance(tool_results[0].get("data"), dict)
        ):
            data = tool_results[0]["data"]
            lang = state.get("user_language", "fr")
            if tool_results[0]["tool_name"] == "get_job":
                updates["final_response"] = (
                    f"Job offer {data.get('job_id')}: {data.get('job_title')} at "
                    f"{data.get('company_name')}.\nDescription: {data.get('job_description')}"
                    if lang == "en"
                    else (
                        f"Offre {data.get('job_id')} : {data.get('job_title')} chez "
                        f"{data.get('company_name')}.\nDescription : {data.get('job_description')}"
                    )
                )
                updates["status"] = "completed"
                return updates
            if tool_results[0]["tool_name"] == "list_jobs":
                jobs = data.get("jobs", [])
                lines = [
                    f"- {j.get('job_id')}: {j.get('job_title')} ({j.get('company_name')})"
                    for j in jobs
                ]
                header = (
                    f"Showing {len(jobs)} of {data.get('total')} available job offers:"
                    if lang == "en"
                    else f"Voici {len(jobs)} offres disponibles sur {data.get('total')} :"
                )
                updates["final_response"] = header + "\n" + "\n".join(lines)
                updates["status"] = "completed"
                return updates

        # Performance & honesty fast-path: if ALL executed tools so far are
        # unavailable or unauthorized, return an honest response directly
        # without spending a second costly CPU LLM inference.
        if (
            self.fast_path_unavailable
            and tool_results
            and all(r.get("status") in {"unavailable", "unauthorized"} for r in tool_results)
        ):
            lang = state.get("user_language", "fr")
            if all(r.get("status") == "unauthorized" for r in tool_results):
                reply = (
                    "Access to the requested business service is not authorized."
                    if lang == "en"
                    else "L'accès au service métier demandé n'est pas autorisé."
                )
            else:
                tools_str = ", ".join(tool_calls_used)
                reply = (
                    f"The requested service ({tools_str}) is currently unavailable. "
                    "No data was fabricated. Please try again once the module is connected."
                    if lang == "en"
                    else (
                        f"Le service métier demandé ({tools_str}) est actuellement indisponible. "
                        "Aucune donnée n'a été inventée. Veuillez réessayer une fois le module connecté."
                    )
                )
            updates["final_response"] = reply
            updates["status"] = "completed"

        return updates

    def _error_handling_node(self, state: AgentState) -> dict[str, Any]:
        lang = state.get("user_language", "fr")
        error_type = state.get("error_type")

        if error_type == "timeout":
            msg = (
                "The local language model timed out while processing your request. "
                "Please try again with a shorter or more specific question."
                if lang == "en"
                else (
                    "Le modèle de langage local a dépassé le délai d'attente (timeout). "
                    "Veuillez réessayer avec une question plus courte ou plus précise."
                )
            )
        elif error_type == "invalid_tool_call":
            msg = (
                "The assistant produced an invalid tool request and stopped safely "
                "without executing any action. Please rephrase your request."
                if lang == "en"
                else (
                    "L'assistant a généré un appel d'outil invalide et s'est arrêté "
                    "en sécurité sans exécuter d'action. Veuillez reformuler votre demande."
                )
            )
        else:
            msg = (
                "The AI inference service is currently unavailable. Please verify "
                "that Ollama is running and try again."
                if lang == "en"
                else (
                    "Le service d'inférence IA est actuellement indisponible. "
                    "Veuillez vérifier qu'Ollama est démarré puis réessayer."
                )
            )

        return {
            "status": "error",
            "final_response": msg,
        }

    def _final_response_node(self, state: AgentState) -> dict[str, Any]:
        reply = (state.get("final_response") or "").strip()
        if not reply:
            reply = (
                "No response could be generated."
                if state.get("user_language") == "en"
                else "Aucune réponse n'a pu être générée."
            )
        return {
            "final_response": reply,
            "status": state.get("status", "completed"),
        }

    # ------------------------------------------------------------------
    # Conditional Routers
    # ------------------------------------------------------------------

    @staticmethod
    def _route_after_guardrail(state: AgentState) -> str:
        return "final_response" if state.get("blocked") else "entity_resolution"

    @staticmethod
    def _route_after_entities(state: AgentState) -> str:
        if state.get("clarification_needed") or state.get("final_response"):
            return "final_response"
        return "llm"

    @staticmethod
    def _route_after_llm(state: AgentState) -> str:
        if state.get("error_type"):
            return "error_handling"
        if state.get("status") == "limit_reached":
            return "final_response"
        if state.get("pending_tool_calls"):
            return "tool_validation"
        return "final_response"

    @staticmethod
    def _route_after_validation(state: AgentState) -> str:
        if state.get("status") == "limit_reached":
            return "final_response"
        if state.get("validated_tool_calls"):
            return "tool_execution"
        return "llm"

    @staticmethod
    def _route_after_execution(state: AgentState) -> str:
        if state.get("final_response"):
            return "final_response"
        return "llm"

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("guardrail", self._guardrail_node)
        graph.add_node("entity_resolution", self._entity_resolution_node)
        graph.add_node("llm", self._llm_node)
        graph.add_node("tool_validation", self._tool_validation_node)
        graph.add_node("tool_execution", self._tool_execution_node)
        graph.add_node("error_handling", self._error_handling_node)
        graph.add_node("final_response", self._final_response_node)

        graph.set_entry_point("guardrail")
        graph.add_conditional_edges(
            "guardrail",
            self._route_after_guardrail,
            {
                "entity_resolution": "entity_resolution",
                "final_response": "final_response",
            },
        )
        graph.add_conditional_edges(
            "entity_resolution",
            self._route_after_entities,
            {
                "llm": "llm",
                "final_response": "final_response",
            },
        )
        graph.add_conditional_edges(
            "llm",
            self._route_after_llm,
            {
                "tool_validation": "tool_validation",
                "error_handling": "error_handling",
                "final_response": "final_response",
            },
        )
        graph.add_conditional_edges(
            "tool_validation",
            self._route_after_validation,
            {
                "tool_execution": "tool_execution",
                "llm": "llm",
                "final_response": "final_response",
            },
        )
        graph.add_conditional_edges(
            "tool_execution",
            self._route_after_execution,
            {
                "llm": "llm",
                "final_response": "final_response",
            },
        )
        graph.add_edge("error_handling", "final_response")
        graph.add_edge("final_response", END)

        return graph.compile()

    # ------------------------------------------------------------------
    # Public Execution Interface (FastAPI-independent)
    # ------------------------------------------------------------------

    def invoke(
        self,
        message: str,
        history: list[dict[str, str]] | None = None,
        conversation_id: str | None = None,
        active_candidate_id: str | None = None,
        active_job_id: str | None = None,
    ) -> AgentResponse:
        """Execute one conversational turn through the LangGraph StateGraph."""
        if not message or not message.strip():
            raise ValueError("User message cannot be empty.")

        lc_messages = _to_langchain_messages(
            message=message.strip(),
            history=history,
            max_history=self.config.max_history_messages,
        )
        initial_state = create_initial_state(
            messages=lc_messages,
            conversation_id=conversation_id,
            active_candidate_id=active_candidate_id,
            active_job_id=active_job_id,
            user_language=detect_language(message),
        )

        start = perf_counter()
        timed_out = False
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(self.graph.invoke, initial_state)
        try:
            final_state = future.result(timeout=self.agent_timeout_seconds)
        except FuturesTimeoutError:
            timed_out = True
            future.cancel()
            lang = initial_state.get("user_language", "fr")
            final_state = {
                **initial_state,
                "status": "error",
                "error_type": "timeout",
                "error": f"Global agent timeout exceeded ({self.agent_timeout_seconds}s).",
                "final_response": (
                    "The assistant exceeded the global response timeout. "
                    "Please try again with a shorter request."
                    if lang == "en"
                    else (
                        "L'assistant a dépassé le délai maximal de réponse. "
                        "Veuillez réessayer avec une question plus courte."
                    )
                ),
            }
        finally:
            executor.shutdown(wait=not timed_out, cancel_futures=True)
        latency = round(perf_counter() - start, 3)

        mlflow_run_id: str | None = None
        if self.track_mlflow:
            status = self.tracker.log_agent_run(
                metrics={
                    "agent_latency_seconds": latency,
                    "agent_tool_calls_count": int(final_state.get("tool_calls_count", 0)),
                    "agent_error_count": 1 if final_state.get("error_type") else 0,
                    "agent_unavailable_tool_count": int(
                        final_state.get("unavailable_tool_count", 0)
                    ),
                    "agent_validation_error_count": int(
                        final_state.get("validation_error_count", 0)
                    ),
                    "agent_blocked_count": 1 if final_state.get("blocked") else 0,
                    "agent_inference_count": int(final_state.get("inference_count", 0)),
                    "input_tokens": int(final_state.get("input_tokens", 0)),
                    "output_tokens": int(final_state.get("output_tokens", 0)),
                },
                model_name=self.llm_manager.model_name,
                model_config=self.config,
                status_label=str(final_state.get("status", "completed")),
            )
            mlflow_run_id = status.get("run_id")

        timing_out = dict(final_state.get("timing_breakdown") or {})
        timing_out["total_agent_seconds"] = latency

        return AgentResponse(
            conversation_id=str(final_state["conversation_id"]),
            reply=str(final_state.get("final_response", "")),
            status=final_state.get("status", "completed"),
            model=self.llm_manager.model_name,
            active_candidate_id=final_state.get("active_candidate_id"),
            active_job_id=final_state.get("active_job_id"),
            tool_calls_used=list(final_state.get("tool_calls_used", [])),
            tool_results=list(final_state.get("tool_results", [])),
            sources=list(final_state.get("sources", [])),
            blocked=bool(final_state.get("blocked", False)),
            blocked_reason=final_state.get("blocked_reason"),
            clarification_needed=bool(final_state.get("clarification_needed", False)),
            error=final_state.get("error"),
            error_type=final_state.get("error_type"),
            latency_seconds=latency,
            input_tokens=int(final_state.get("input_tokens", 0)),
            output_tokens=int(final_state.get("output_tokens", 0)),
            validation_error_count=int(final_state.get("validation_error_count", 0)),
            unavailable_tool_count=int(final_state.get("unavailable_tool_count", 0)),
            mlflow_run_id=mlflow_run_id,
            timing_breakdown=timing_out,
        )
