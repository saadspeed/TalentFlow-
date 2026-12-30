# TalentFlow AI — Handoff Frontend C5 (vérifié sur OpenAPI FastAPI)

> Document destiné au responsable frontend (**Saad**) pour l'intégration sans ambiguïté de l'Assistant IA (`frontend/src/pages/Assistant.jsx` et `frontend/src/services/api.js`).
> **Note** : toutes les URLs côté frontend sont relatives (`/api/assistant/...`). En développement local, `frontend/vite.config.js` proxifie `/api` vers `http://127.0.0.1:8001` : démarrer FastAPI avec `uvicorn backend.main:app --host 127.0.0.1 --port 8001` (ou aligner le port sur `8000` d'un commun accord).

---

## 1. `POST /api/assistant/chat`
- **Headers** : `Content-Type: application/json` (+ `Authorization: Bearer <token>` en production ; `X-Recruiter-Id` optionnel en développement local, par défaut `dev_recruiter`).
- **Corps JSON (`AssistantChatRequest`, `extra="forbid"`)** :
```json
{
  "message": "Donne-moi les détails de job_00001.",
  "history": [
    { "role": "user", "content": "..." },
    { "role": "assistant", "content": "..." }
  ],
  "session_id": "sess_xxxxxxxxxxxx"
}
```
  - `message` : `1..2000` caractères (requis).
  - `history` : max `20` messages `user`/`assistant` (les rôles `system`/`tool` injectés par le client sont ignorés côté serveur).
  - `session_id` : optionnel (généré automatiquement au 1er tour et à renvoyer aux tours suivants pour la mémoire persistante PostgreSQL).
- **Réponse `200 OK` (`AssistantChatResponse`)** :
```json
{
  "reply": "Offre job_00001 : Sales Specialist chez Google...",
  "sources": [{ "type": "job", "id": "job_00001" }],
  "session_id": "sess_xxxxxxxxxxxx",
  "status": "completed | blocked | clarification_needed | limit_reached | error",
  "active_candidate_id": null,
  "active_job_id": "job_00001",
  "tool_calls_used": ["get_job"],
  "latency_seconds": 88.372,
  "model": "llama3.1:8b"
}
```
- **Codes d'erreur** : `401` (auth requise en production), `403` (accès interdit à la session d'un autre recruteur), `422` (payload invalide ou champ interdit comme `user_id`/`role`), `429` (file d'inférence CPU saturée).

## 2. `GET /api/assistant/health`
- **Réponse `200 OK`** :
```json
{
  "status": "ready | degraded",
  "ollama_available": true,
  "postgres_available": true,
  "model": "llama3.1:8b",
  "model_installed": true,
  "mlflow_available": true,
  "adapters": {
    "get_job": "connected",
    "list_jobs": "connected",
    "search_candidates": "unavailable",
    "analyze_cv": "unavailable",
    "match_candidate": "unavailable",
    "recommend_candidates": "unavailable",
    "generate_interview": "unavailable",
    "get_recruitment_status": "unavailable"
  }
}
```

## 3. Gestion des sessions (`GET /api/assistant/sessions`, `DELETE /api/assistant/sessions/{session_id}`)
- `GET /api/assistant/sessions` → `{ "sessions": [{ "session_id", "active_candidate_id", "active_job_id", "updated_at", "expires_at" }] }` (uniquement celles du recruteur authentifié).
- `DELETE /api/assistant/sessions/{session_id}` → `{ "session_id": "...", "deleted": true }` (`403` si autre utilisateur, `404` si introuvable).

## 4. Extensions multimodales optionnelles (`multipart/form-data`)
- `POST /api/assistant/audio/transcribe` (`file`: WAV/MP3/M4A/WebM max 10 Mo, `language` optionnel) → `{ "normalized_text", "detected_language", "requires_confirmation": true, ... }`.
- `POST /api/assistant/image/extract` (`file`: PNG/JPG/JPEG max 8 Mo) → `{ "sanitized_text", "mean_confidence", "injection_patterns_sanitized", "requires_confirmation": true, ... }`.
- Le texte confirmé par le recruteur est ensuite envoyé à `POST /api/assistant/chat`.
