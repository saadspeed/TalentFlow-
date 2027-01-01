"""FastAPI router for TalentFlow AI Assistant (Module 7 — Phase 7).

Compatible with `frontend/src/pages/Assistant.jsx` (`POST /api/assistant/chat`)
while adding persistent user-isolated sessions, concurrency limiting, strict
input validation, server-side identity enforcement, and privacy-safe MLflow
observability.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
import queue
import threading
from time import perf_counter
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, UploadFile, status
from fastapi.responses import StreamingResponse
import psycopg
from pydantic import BaseModel, ConfigDict, Field

from mlops.config import config as mlops_config
from mlops.tracking import TrackingManager, get_tracking_manager
from src.assistant.agent import TalentFlowAgent
from src.assistant.audio import (
    AudioEngineUnavailableError,
    AudioValidationError,
    LocalAudioTranscriber,
    TranscriptionResult,
)
from src.assistant.adapters.rag_adapter import (
    reset_active_rag_user_id,
    set_active_rag_user_id,
)
from src.assistant.config import config as assistant_config
from src.assistant.feedback import FeedbackCategory, FeedbackStore, FeedbackSummary
from src.assistant.rag import HRDocumentMeta, HRDocumentRAGStore, RAGSearchResult
from src.assistant.streaming import build_stream_event, format_sse
from src.assistant.documents import (
    DocumentContextInput,
    DocumentEngineUnavailableError,
    DocumentExtractionResult,
    DocumentValidationError,
    LocalDocumentExtractor,
)
from src.assistant.vision import (
    ImageValidationError,
    LocalImageOCR,
    OCREngineUnavailableError,
    OCRExtractionResult,
)
from src.assistant.memory import (
    PostgresSessionStore,
    SessionAccessDeniedError,
    SessionNotFoundError,
    SessionStore,
    sanitize_history_messages,
)


router = APIRouter(prefix="/api/assistant", tags=["Assistant IA"])

MAX_CONCURRENT_INFERENCES = max(
    1, int(os.getenv("ASSISTANT_MAX_CONCURRENT_INFERENCES", "1"))
)
CONCURRENCY_WAIT_SECONDS = float(
    os.getenv("ASSISTANT_CONCURRENCY_WAIT_SECONDS", "5.0")
)
_inference_semaphore = threading.Semaphore(MAX_CONCURRENT_INFERENCES)


# ---------------------------------------------------------------------------
# Server-side Identity / Auth (injectable for tests, strict in production)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuthenticatedRecruiter:
    """Server-determined recruiter identity (never read from request body)."""

    user_id: str
    role: str = "recruiter"


def get_current_recruiter(
    x_recruiter_id: str | None = Header(default=None, alias="X-Recruiter-Id"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> AuthenticatedRecruiter:
    """Resolve authenticated recruiter identity on the server side."""
    expected_token = os.getenv("ASSISTANT_API_TOKEN", "").strip()
    env = os.getenv("MLOPS_ENVIRONMENT", mlops_config.environment).strip().lower()

    if expected_token:
        bearer = (authorization or "").strip()
        if bearer != f"Bearer {expected_token}":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required for assistant endpoints.",
            )
    elif env == "production":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Assistant authentication must be configured in production.",
        )

    uid = (x_recruiter_id or "").strip()
    if not uid:
        if env == "production":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authenticated recruiter identity header is required.",
            )
        uid = "dev_recruiter"

    if len(uid) > 64:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid recruiter identifier.",
        )

    return AuthenticatedRecruiter(user_id=uid, role="recruiter")


# ---------------------------------------------------------------------------
# Pydantic Schemas (extra="forbid" prevents body role/user_id spoofing)
# ---------------------------------------------------------------------------


class ChatHistoryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = Field(min_length=1, max_length=20)
    content: str = Field(min_length=1, max_length=2000)


class AssistantChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatHistoryItem] = Field(default_factory=list, max_length=20)
    session_id: str | None = Field(default=None, min_length=1, max_length=64)
    document_context: DocumentContextInput | None = None


class AssistantChatResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reply: str
    sources: list[dict[str, str]] = Field(default_factory=list)
    session_id: str
    status: str
    active_candidate_id: str | None = None
    active_job_id: str | None = None
    tool_calls_used: list[str] = Field(default_factory=list)
    latency_seconds: float
    model: str


class SessionSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    active_candidate_id: str | None = None
    active_job_id: str | None = None
    updated_at: str
    expires_at: str


class SessionListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sessions: list[SessionSummary]


# ---------------------------------------------------------------------------
# Dependency Providers (overridable in unit tests via app.dependency_overrides)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_assistant_agent() -> TalentFlowAgent:
    return TalentFlowAgent(
        track_mlflow=False,
        fast_path_unavailable=True,
        fast_path_greetings=True,
        fast_path_factual_read=True,
    )


@lru_cache(maxsize=1)
def get_session_store() -> SessionStore:
    return PostgresSessionStore()


def get_tracker() -> TrackingManager:
    return get_tracking_manager()


@lru_cache(maxsize=1)
def get_audio_transcriber() -> LocalAudioTranscriber:
    return LocalAudioTranscriber()


@lru_cache(maxsize=1)
def get_image_ocr() -> LocalImageOCR:
    return LocalImageOCR()


@lru_cache(maxsize=1)
def get_document_extractor() -> LocalDocumentExtractor:
    return LocalDocumentExtractor(image_ocr=get_image_ocr())


@lru_cache(maxsize=1)
def get_feedback_store() -> FeedbackStore:
    return FeedbackStore()


@lru_cache(maxsize=1)
def get_hr_rag_store() -> HRDocumentRAGStore:
    return HRDocumentRAGStore(extractor=get_document_extractor())


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/health")
def assistant_health(
    agent: TalentFlowAgent = Depends(get_assistant_agent),
    tracker: TrackingManager = Depends(get_tracker),
) -> dict[str, Any]:
    """Check health of Ollama LLM, PostgreSQL, MLflow tracking, and tool adapters."""
    from src.assistant.adapters.postgres_adapter import default_postgres_connection

    llm_status = agent.llm_manager.health_check()
    mlflow_status = tracker.health_check()
    adapters_status = agent.adapters.list_statuses()

    postgres_available = False
    try:
        with default_postgres_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        postgres_available = True
    except Exception:
        postgres_available = False

    overall = (
        "ready"
        if llm_status.get("status") == "ready" and postgres_available
        else "degraded"
    )
    return {
        "status": overall,
        "ollama_available": bool(llm_status.get("ollama_available")),
        "postgres_available": postgres_available,
        "model": llm_status.get("model", assistant_config.model_name),
        "model_installed": llm_status.get("model_installed"),
        "mlflow_available": bool(mlflow_status.get("mlflow_available")),
        "adapters": adapters_status,
    }


@router.post("/chat", response_model=AssistantChatResponse)
def assistant_chat(
    payload: AssistantChatRequest,
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    agent: TalentFlowAgent = Depends(get_assistant_agent),
    store: SessionStore = Depends(get_session_store),
    tracker: TrackingManager = Depends(get_tracker),
) -> AssistantChatResponse:
    """Process one recruiter message through the LangGraph assistant."""
    api_start = perf_counter()

    # 1. Load or create user-isolated persistent session
    session_record = None
    memory_used = 0
    prior_candidate_id: str | None = None
    prior_job_id: str | None = None
    effective_history: list[dict[str, str]] = []

    try:
        if payload.session_id:
            try:
                session_record = store.get_session(
                    payload.session_id,
                    user_id=recruiter.user_id,
                    max_messages=assistant_config.max_history_messages,
                )
                memory_used = 1
            except SessionNotFoundError:
                session_record = store.create_session(
                    user_id=recruiter.user_id,
                    session_id=payload.session_id,
                )
        else:
            session_record = store.create_session(user_id=recruiter.user_id)

        prior_candidate_id = session_record.active_candidate_id
        prior_job_id = session_record.active_job_id
        if session_record.messages:
            effective_history = list(session_record.messages)
    except SessionAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied to this conversation session.",
        )
    except (psycopg.Error, OSError, ValueError):
        # Graceful degradation if PostgreSQL session store is temporarily down
        session_record = None

    # Merge sanitized client history only when no server history exists yet
    if not effective_history and payload.history:
        effective_history = sanitize_history_messages(
            [item.model_dump() for item in payload.history],
            max_messages=assistant_config.max_history_messages,
        )

    # 2. Enforce concurrency limit to protect local CPU/RAM
    acquired = _inference_semaphore.acquire(timeout=CONCURRENCY_WAIT_SECONDS)
    if not acquired:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Assistant inference queue is busy. Please retry shortly.",
        )

    rag_tok = set_active_rag_user_id(recruiter.user_id)
    try:
        agent_res = agent.invoke(
            message=payload.message,
            history=effective_history,
            conversation_id=session_record.session_id if session_record else payload.session_id,
            active_candidate_id=prior_candidate_id,
            active_job_id=prior_job_id,
            document_context=payload.document_context,
        )
    finally:
        reset_active_rag_user_id(rag_tok)
        _inference_semaphore.release()

    # 3. Persist completed turn safely
    session_id = session_record.session_id if session_record else agent_res.conversation_id
    if session_record is not None:
        try:
            store.append_turn(
                session_id=session_record.session_id,
                user_id=recruiter.user_id,
                user_message=payload.message,
                assistant_reply=agent_res.reply,
                active_candidate_id=agent_res.active_candidate_id,
                active_job_id=agent_res.active_job_id,
            )
        except (psycopg.Error, OSError, SessionNotFoundError):
            pass

    api_latency = round(perf_counter() - api_start, 3)

    # 4. Privacy-safe MLflow observability (never blocks response)
    tracker.log_agent_run(
        metrics={
            "api_response_time_seconds": api_latency,
            "agent_latency_seconds": agent_res.latency_seconds,
            "agent_tool_calls_count": len(agent_res.tool_calls_used),
            "agent_error_count": 1 if agent_res.error_type else 0,
            "agent_timeout_count": 1 if agent_res.error_type == "timeout" else 0,
            "agent_service_failure_count": 1 if agent_res.error_type == "ollama_error" else 0,
            "agent_unavailable_tool_count": agent_res.unavailable_tool_count,
            "agent_validation_error_count": agent_res.validation_error_count,
            "agent_blocked_count": 1 if agent_res.blocked else 0,
            "agent_memory_used": memory_used,
            "input_tokens": agent_res.input_tokens,
            "output_tokens": agent_res.output_tokens,
        },
        model_name=agent_res.model,
        model_config=agent.config,
        status_label=agent_res.status,
    )

    return AssistantChatResponse(
        reply=agent_res.reply,
        sources=(
            [*agent_res.sources, {"type": "document", "id": payload.document_context.filename}]
            if payload.document_context is not None
            else agent_res.sources
        ),
        session_id=session_id,
        status=agent_res.status,
        active_candidate_id=agent_res.active_candidate_id,
        active_job_id=agent_res.active_job_id,
        tool_calls_used=agent_res.tool_calls_used,
        latency_seconds=api_latency,
        model=agent_res.model,
    )


@router.post("/chat/stream")
async def assistant_chat_stream(
    request: Request,
    payload: AssistantChatRequest,
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    agent: TalentFlowAgent = Depends(get_assistant_agent),
    store: SessionStore = Depends(get_session_store),
    tracker: TrackingManager = Depends(get_tracker),
) -> StreamingResponse:
    """Stream real observable LangGraph execution events and final reply chunks via SSE."""
    request_id = f"req_{uuid4().hex[:12]}"
    api_start = perf_counter()

    # 1. Load or create user-isolated persistent session
    session_record = None
    prior_candidate_id: str | None = None
    prior_job_id: str | None = None
    effective_history: list[dict[str, str]] = []
    memory_used = 0

    try:
        if payload.session_id:
            try:
                session_record = store.get_session(
                    payload.session_id,
                    user_id=recruiter.user_id,
                    max_messages=assistant_config.max_history_messages,
                )
                memory_used = 1
            except SessionNotFoundError:
                session_record = store.create_session(
                    user_id=recruiter.user_id,
                    session_id=payload.session_id,
                )
        else:
            session_record = store.create_session(user_id=recruiter.user_id)

        prior_candidate_id = session_record.active_candidate_id
        prior_job_id = session_record.active_job_id
        if session_record.messages:
            effective_history = list(session_record.messages)
    except SessionAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied to this conversation session.",
        )
    except (psycopg.Error, OSError, ValueError):
        session_record = None

    if not effective_history and payload.history:
        effective_history = sanitize_history_messages(
            [item.model_dump() for item in payload.history],
            max_messages=assistant_config.max_history_messages,
        )

    acquired = _inference_semaphore.acquire(timeout=CONCURRENCY_WAIT_SECONDS)
    if not acquired:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Assistant inference queue is busy. Please retry shortly.",
        )

    cancel_event = threading.Event()
    event_queue: queue.Queue[Any] = queue.Queue()
    _DONE = object()

    def _worker() -> None:
        final_agent_res = None
        rag_tok = set_active_rag_user_id(recruiter.user_id)
        try:
            for ev, maybe_resp in agent.invoke_stream(
                message=payload.message,
                history=effective_history,
                conversation_id=session_record.session_id if session_record else payload.session_id,
                active_candidate_id=prior_candidate_id,
                active_job_id=prior_job_id,
                document_context=payload.document_context,
                request_id=request_id,
                cancel_event=cancel_event,
            ):
                if maybe_resp is not None:
                    final_agent_res = maybe_resp
                event_queue.put(ev)
        except Exception as exc:
            event_queue.put(
                build_stream_event(
                    request_id=request_id,
                    session_id=session_record.session_id if session_record else payload.session_id,
                    event_type="error",
                    step="stream",
                    status="error",
                    duration_seconds=perf_counter() - api_start,
                    message=f"Streaming error ({type(exc).__name__}).",
                )
            )
        finally:
            if final_agent_res is not None and not cancel_event.is_set():
                if session_record is not None:
                    try:
                        store.append_turn(
                            session_id=session_record.session_id,
                            user_id=recruiter.user_id,
                            user_message=payload.message,
                            assistant_reply=final_agent_res.reply,
                            active_candidate_id=final_agent_res.active_candidate_id,
                            active_job_id=final_agent_res.active_job_id,
                        )
                    except (psycopg.Error, OSError, SessionNotFoundError):
                        pass

                tracker.log_agent_run(
                    metrics={
                        "api_response_time_seconds": round(perf_counter() - api_start, 3),
                        "agent_latency_seconds": final_agent_res.latency_seconds,
                        "agent_tool_calls_count": len(final_agent_res.tool_calls_used),
                        "agent_error_count": 1 if final_agent_res.error_type else 0,
                        "agent_timeout_count": 1 if final_agent_res.error_type == "timeout" else 0,
                        "agent_service_failure_count": 1 if final_agent_res.error_type == "ollama_error" else 0,
                        "agent_unavailable_tool_count": final_agent_res.unavailable_tool_count,
                        "agent_validation_error_count": final_agent_res.validation_error_count,
                        "agent_blocked_count": 1 if final_agent_res.blocked else 0,
                        "agent_memory_used": memory_used,
                        "input_tokens": final_agent_res.input_tokens,
                        "output_tokens": final_agent_res.output_tokens,
                    },
                    model_name=final_agent_res.model,
                    model_config=agent.config,
                    status_label=final_agent_res.status,
                )
                try:
                    get_feedback_store().register_response(
                        user_id=recruiter.user_id,
                        session_id=session_record.session_id if session_record else final_agent_res.conversation_id,
                        response_id=request_id,
                        tool_used=(
                            final_agent_res.tool_calls_used[0]
                            if final_agent_res.tool_calls_used
                            else None
                        ),
                        latency_seconds=round(perf_counter() - api_start, 3),
                        model_name=final_agent_res.model,
                    )
                except Exception:
                    pass

            reset_active_rag_user_id(rag_tok)
            _inference_semaphore.release()
            event_queue.put(_DONE)

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    async def _sse_generator():
        import asyncio

        heartbeat_interval = 10.0
        last_emit = perf_counter()
        try:
            while True:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                try:
                    item = event_queue.get_nowait()
                except queue.Empty:
                    if perf_counter() - last_emit >= heartbeat_interval:
                        hb = build_stream_event(
                            request_id=request_id,
                            session_id=session_record.session_id if session_record else payload.session_id,
                            event_type="heartbeat",
                            step="waiting",
                            status="running",
                            duration_seconds=perf_counter() - api_start,
                            message="Exécution en cours…",
                        )
                        yield format_sse(hb)
                        last_emit = perf_counter()
                    await asyncio.sleep(0.05)
                    continue

                if item is _DONE:
                    break
                yield format_sse(item)
                last_emit = perf_counter()
        finally:
            cancel_event.set()

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/sessions", response_model=SessionListResponse)
def list_assistant_sessions(
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    store: SessionStore = Depends(get_session_store),
) -> SessionListResponse:
    """List non-expired sessions owned by the authenticated recruiter."""
    try:
        records = store.list_sessions(user_id=recruiter.user_id)
    except (psycopg.Error, OSError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session storage is currently unavailable.",
        )

    return SessionListResponse(
        sessions=[
            SessionSummary(
                session_id=r.session_id,
                active_candidate_id=r.active_candidate_id,
                active_job_id=r.active_job_id,
                updated_at=r.updated_at.isoformat(),
                expires_at=r.expires_at.isoformat(),
            )
            for r in records
        ]
    )


@router.delete("/sessions/{session_id}")
def delete_assistant_session(
    session_id: str,
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    store: SessionStore = Depends(get_session_store),
) -> dict[str, Any]:
    """Delete a session owned by the authenticated recruiter."""
    try:
        deleted = store.delete_session(session_id=session_id, user_id=recruiter.user_id)
    except SessionAccessDeniedError:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied to delete this session.",
        )
    except (psycopg.Error, OSError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Session storage is currently unavailable.",
        )

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found.",
        )
    return {"session_id": session_id, "deleted": True}


@router.post("/audio/transcribe", response_model=TranscriptionResult)
async def transcribe_assistant_audio(
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    transcriber: LocalAudioTranscriber = Depends(get_audio_transcriber),
    tracker: TrackingManager = Depends(get_tracker),
) -> TranscriptionResult:
    """Transcribe a voice question locally (WAV/MP3/M4A/WebM) for recruiter confirmation."""
    raw_bytes = await file.read(transcriber.config.max_file_bytes + 1)
    if len(raw_bytes) > transcriber.config.max_file_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Audio file exceeds maximum size of {transcriber.config.max_file_bytes} bytes.",
        )

    acquired = _inference_semaphore.acquire(timeout=CONCURRENCY_WAIT_SECONDS)
    if not acquired:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Inference queue is busy. Please retry shortly.",
        )

    try:
        result = transcriber.transcribe_bytes(
            data=raw_bytes,
            filename=file.filename or "audio.wav",
            language=language,
        )
    except AudioValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except AudioEngineUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )
    finally:
        _inference_semaphore.release()

    # Privacy-safe MLflow tracking (ZERO audio files or transcript text logged)
    tracker.log_module_experiment(
        module="audio",
        model_name=result.model_name,
        model_version=result.compute_type,
        metrics={
            "audio_latency_seconds": result.latency_seconds,
            "audio_duration_seconds": result.duration_seconds,
            **(
                {"audio_rtf": result.real_time_factor}
                if result.real_time_factor is not None
                else {}
            ),
            "audio_error_rate": 0.0,
        },
        hyperparameters={"detected_language": result.detected_language},
        run_name=f"audio-{result.model_name}",
    )
    return result


_ALLOWED_IMAGE_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "application/octet-stream",
    "",
}


@router.post("/image/extract", response_model=OCRExtractionResult)
async def extract_assistant_image_text(
    file: UploadFile = File(...),
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    ocr: LocalImageOCR = Depends(get_image_ocr),
    tracker: TrackingManager = Depends(get_tracker),
) -> OCRExtractionResult:
    """Extract text locally from a PNG/JPEG/WEBP image for recruiter confirmation."""
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type not in _ALLOWED_IMAGE_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported image MIME type '{content_type}'. Allowed: PNG, JPEG, WEBP.",
        )

    raw_bytes = await file.read(ocr.config.max_file_bytes + 1)
    if len(raw_bytes) > ocr.config.max_file_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Image file exceeds maximum size of {ocr.config.max_file_bytes} bytes.",
        )

    acquired = _inference_semaphore.acquire(timeout=CONCURRENCY_WAIT_SECONDS)
    if not acquired:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Inference queue is busy. Please retry shortly.",
        )

    try:
        result = ocr.extract_bytes(
            data=raw_bytes,
            filename=file.filename or "document.png",
        )
    except ImageValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except OCREngineUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )
    finally:
        _inference_semaphore.release()

    # Privacy-safe MLflow tracking (ZERO image binaries or OCR text logged)
    tracker.log_module_experiment(
        module="ocr",
        model_name=result.engine_name,
        model_version=result.languages_used,
        metrics={
            "ocr_latency_seconds": result.latency_seconds,
            **(
                {"ocr_confidence": result.mean_confidence}
                if result.mean_confidence is not None
                else {}
            ),
            "ocr_error_rate": 0.0,
        },
        hyperparameters={
            "languages_used": result.languages_used,
            "redacted_injections": result.injection_patterns_sanitized,
        },
        run_name=f"ocr-{result.engine_name}",
    )
    return result


_ALLOWED_DOCUMENT_MIME_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "application/octet-stream",
    "",
}


@router.post("/document/extract", response_model=DocumentExtractionResult)
async def extract_assistant_document_text(
    file: UploadFile = File(...),
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    extractor: LocalDocumentExtractor = Depends(get_document_extractor),
    tracker: TrackingManager = Depends(get_tracker),
) -> DocumentExtractionResult:
    """Extract text locally from PDF (text/scanned), DOCX, TXT, or image files."""
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type not in _ALLOWED_DOCUMENT_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Type MIME non supporté '{content_type}'. "
                "Formats autorisés : PDF, DOCX, TXT, PNG, JPEG, WEBP."
            ),
        )

    raw_bytes = await file.read(extractor.config.max_file_bytes + 1)
    if len(raw_bytes) > extractor.config.max_file_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Le document dépasse la taille maximale de "
                f"{extractor.config.max_file_bytes} octets."
            ),
        )

    acquired = _inference_semaphore.acquire(timeout=CONCURRENCY_WAIT_SECONDS)
    if not acquired:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Inference queue is busy. Please retry shortly.",
        )

    try:
        result = extractor.extract_bytes(
            data=raw_bytes,
            filename=file.filename or "document.pdf",
        )
    except DocumentValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except DocumentEngineUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )
    finally:
        _inference_semaphore.release()

    # Privacy-safe MLflow tracking (ZERO raw document binaries or extracted text logged)
    tracker.log_module_experiment(
        module="documents",
        model_name=result.extraction_method,
        model_version=result.document_type,
        metrics={
            "doc_extraction_latency_seconds": result.latency_seconds,
            "doc_page_count": float(result.page_count),
            "doc_ocr_pages_count": float(result.ocr_pages_count),
            "doc_table_count": float(result.table_count),
            "doc_size_bytes": float(result.size_bytes),
            "doc_char_count": float(result.char_count),
            "doc_estimated_tokens": float(result.estimated_tokens),
            "doc_injection_sanitized_count": float(result.injection_patterns_sanitized),
            "doc_success_rate": 1.0,
        },
        hyperparameters={
            "document_type": result.document_type,
            "extraction_method": result.extraction_method,
        },
        run_name=f"doc-{result.document_type}",
    )
    return result


# ---------------------------------------------------------------------------
# Hardware-Aware Performance Endpoints (Phase 2, 3 & 6)
# ---------------------------------------------------------------------------


class HardwareProfileUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile: str = Field(pattern="^(AUTO|ECO|BALANCED|PERFORMANCE)$")


@router.get("/hardware")
def get_assistant_hardware(
    agent: TalentFlowAgent = Depends(get_assistant_agent),
) -> dict[str, Any]:
    """Return real detected hardware, Ollama runtime split, and active adaptive profile."""
    from src.hardware import get_runtime_performance_manager

    runtime = get_runtime_performance_manager()
    snapshot = runtime.get_snapshot(
        ollama_base_url=agent.config.base_url,
        refresh=True,
        include_ollama=True,
    )
    perf = runtime.get_active_config(
        ollama_base_url=agent.config.base_url,
        refresh_hardware=False,
    )
    return {
        "hardware": snapshot.model_dump(),
        "performance": perf.model_dump(),
        "runtime_options": runtime.get_ollama_options(perf),
        "active_model": agent.config.model_name,
        "agent_config": {
            "num_thread": agent.config.num_thread,
            "num_ctx": agent.config.num_ctx,
            "num_predict": agent.config.num_predict,
            "keep_alive": agent.config.keep_alive,
            "timeout": agent.config.timeout,
            "agent_timeout_seconds": agent.agent_timeout_seconds,
        },
    }


@router.put("/hardware/profile")
def update_assistant_hardware_profile(
    payload: HardwareProfileUpdateRequest,
    authorization: str | None = Header(default=None, alias="Authorization"),
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    agent: TalentFlowAgent = Depends(get_assistant_agent),
    transcriber: LocalAudioTranscriber = Depends(get_audio_transcriber),
) -> dict[str, Any]:
    """Live-apply an adaptive performance profile to running agent & services."""
    admin_token = os.getenv("ASSISTANT_ADMIN_TOKEN", "").strip()
    env = os.getenv("MLOPS_ENVIRONMENT", mlops_config.environment).strip().lower()
    if admin_token:
        bearer = (authorization or "").strip()
        if bearer != f"Bearer {admin_token}":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin authorization required to change shared server hardware profile.",
            )
    elif env == "production":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="ASSISTANT_ADMIN_TOKEN must be configured to change hardware profile in production.",
        )

    from src.hardware import get_runtime_performance_manager

    runtime = get_runtime_performance_manager()
    snapshot, perf, applied = runtime.apply_profile(
        payload.profile,
        ollama_base_url=agent.config.base_url,
        agent=agent,
        transcriber=transcriber,
    )
    return {
        "updated_by": recruiter.user_id,
        "performance": perf.model_dump(),
        "hardware": snapshot.model_dump(),
        "applied_targets": applied,
        "active_agent_config": {
            "num_thread": agent.config.num_thread,
            "num_ctx": agent.config.num_ctx,
            "num_predict": agent.config.num_predict,
            "keep_alive": agent.config.keep_alive,
            "timeout": agent.config.timeout,
            "agent_timeout_seconds": agent.agent_timeout_seconds,
        },
    }


# ---------------------------------------------------------------------------
# Recruiter Feedback Loop Endpoints (Phase 3 — Privacy-Safe MLflow)
# ---------------------------------------------------------------------------


class FeedbackSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    session_id: str = Field(min_length=1, max_length=64)
    response_id: str = Field(min_length=1, max_length=64)
    helpful: bool
    category: FeedbackCategory | None = None
    comment: str | None = Field(default=None, max_length=500)
    tool_used: str | None = Field(default=None, max_length=64)
    latency_seconds: float | None = Field(default=None, ge=0.0)


@router.post("/feedback")
def submit_assistant_feedback(
    payload: FeedbackSubmitRequest,
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    agent: TalentFlowAgent = Depends(get_assistant_agent),
    feedback_store: FeedbackStore = Depends(get_feedback_store),
    tracker: TrackingManager = Depends(get_tracker),
) -> dict[str, Any]:
    """Record or update recruiter feedback idempotently (zero PII logged to MLflow)."""
    # Prefer authoritative server-recorded metadata when present (never trust spoofed latency)
    server_meta = feedback_store.get_response_meta(
        user_id=recruiter.user_id,
        session_id=payload.session_id,
        response_id=payload.response_id,
    )
    auth_tool = str(server_meta["tool_used"]) if server_meta and server_meta.get("tool_used") else payload.tool_used
    auth_latency = (
        float(server_meta["latency_seconds"])
        if server_meta and server_meta.get("latency_seconds") is not None
        else payload.latency_seconds
    )

    rec = feedback_store.submit_feedback(
        user_id=recruiter.user_id,
        session_id=payload.session_id,
        response_id=payload.response_id,
        helpful=payload.helpful,
        category=payload.category,
        comment=payload.comment,
        tool_used=auth_tool,
        latency_seconds=auth_latency,
        model_name=agent.config.model_name,
        prompt_version=getattr(agent, "prompt_profile", "optimized"),
        hardware_profile=os.getenv("TALENTFLOW_PERFORMANCE_PROFILE", "AUTO"),
    )
    summary = feedback_store.get_summary(user_id=recruiter.user_id)

    # Privacy-safe MLflow tracking (ZERO raw comments, prompts, CVs, or user_ids)
    metrics: dict[str, float] = {
        "feedback_total_count": float(summary.total_count),
        "feedback_positive_count": float(summary.positive_count),
        "feedback_negative_count": float(summary.negative_count),
    }
    if summary.satisfaction_rate is not None:
        metrics["feedback_satisfaction_rate"] = float(summary.satisfaction_rate)
    if summary.mean_latency_seconds is not None:
        metrics["feedback_mean_latency_seconds"] = float(summary.mean_latency_seconds)

    tracker.log_module_experiment(
        module="feedback",
        model_name=agent.config.model_name,
        model_version=getattr(agent, "prompt_profile", "optimized"),
        metrics=metrics,
        hyperparameters={
            "hardware_profile": os.getenv("TALENTFLOW_PERFORMANCE_PROFILE", "AUTO"),
            "categories_count": len(summary.by_category),
        },
        run_name="feedback-aggregate",
    )
    return {
        "response_id": rec.response_id,
        "session_id": rec.session_id,
        "helpful": rec.helpful,
        "category": rec.category,
        "is_update": rec.is_update,
        "summary": summary.model_dump(),
    }


@router.get("/feedback/summary", response_model=FeedbackSummary)
def get_assistant_feedback_summary(
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    feedback_store: FeedbackStore = Depends(get_feedback_store),
) -> FeedbackSummary:
    """Return anonymized recruiter-scoped aggregate feedback metrics."""
    return feedback_store.get_summary(user_id=recruiter.user_id)


# ---------------------------------------------------------------------------
# HR Document RAG Knowledge Base Endpoints (Phase 6 — Isolated from Bilal)
# ---------------------------------------------------------------------------


class KBSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=4, ge=1, le=10)


@router.post("/kb/documents")
async def upload_hr_kb_document(
    file: UploadFile = File(...),
    shared: bool = Form(default=False),
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    rag_store: HRDocumentRAGStore = Depends(get_hr_rag_store),
) -> dict[str, Any]:
    """Ingest an authorized HR document into the isolated RAG knowledge base."""
    raw_bytes = await file.read(rag_store.extractor.config.max_file_bytes + 1)
    if len(raw_bytes) > rag_store.extractor.config.max_file_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Document exceeds maximum allowed size.",
        )
    try:
        meta, is_dup = rag_store.ingest_bytes(
            data=raw_bytes,
            filename=file.filename or "hr_doc.pdf",
            owner_id=recruiter.user_id,
            shared=shared,
        )
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except DocumentEngineUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))

    return {"document": meta.model_dump(), "is_duplicate": is_dup}


@router.get("/kb/documents", response_model=list[HRDocumentMeta])
def list_hr_kb_documents(
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    rag_store: HRDocumentRAGStore = Depends(get_hr_rag_store),
) -> list[HRDocumentMeta]:
    """List HR knowledge-base documents accessible to the authenticated recruiter."""
    return rag_store.list_documents(user_id=recruiter.user_id)


@router.delete("/kb/documents/{doc_id}")
def delete_hr_kb_document(
    doc_id: str,
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    rag_store: HRDocumentRAGStore = Depends(get_hr_rag_store),
) -> dict[str, Any]:
    """Delete an HR knowledge-base document owned by the authenticated recruiter."""
    deleted = rag_store.delete_document(doc_id=doc_id, user_id=recruiter.user_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found or access denied.",
        )
    return {"doc_id": doc_id, "deleted": True}


@router.post("/kb/search", response_model=list[RAGSearchResult])
def search_hr_kb_documents(
    payload: KBSearchRequest,
    recruiter: AuthenticatedRecruiter = Depends(get_current_recruiter),
    rag_store: HRDocumentRAGStore = Depends(get_hr_rag_store),
) -> list[RAGSearchResult]:
    """Search authorized HR policy/procedure documents (separate from search_candidates)."""
    return rag_store.search(
        query=payload.query,
        user_id=recruiter.user_id,
        top_k=payload.top_k,
    )
