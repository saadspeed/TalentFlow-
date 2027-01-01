# TalentFlow AI — Rapport d'intégration multimodale & Hardware-Aware AI (C5)

> **Date** : 1er janvier 2027  
> **Branche** : `integration/c5-final`  
> **Responsable** : Aymane — C5 (Modules 7 & 9 + Audio/OCR/Documents)  
> **Modèle LLM** : `llama3.1:8b` (Ollama local, sans téléchargement de nouveau modèle)

---

## 1. Cause exacte & correction du bug OCR > 2 000 caractères

- **Cause** : `frontend/src/pages/Assistant.jsx` concaténait le texte OCR et la question utilisateur dans `composedPayload`, envoyé dans `message` ; `backend/routers/assistant.py` imposait `message: str = Field(min_length=1, max_length=2000)`.
- **Correction** :
  - `message` reste strictement réservé à la **question utilisateur** (`max_length=2000`).
  - Nouveau champ structuré optionnel `document_context: DocumentContextInput | None = None` (`filename`, `document_type`, `extracted_text` jusqu'à `60 000` caractères, `page_count`, `extraction_method`, `metadata`).
  - Nouveau gestionnaire [context_manager.py](file:///c:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/assistant/documents/context_manager.py) : nettoyage, neutralisation des injections de prompt (`[REDACTED_INSTRUCTION]`), segmentation par paragraphes avec chevauchement, sélection des passages les plus pertinents selon la question et budget en tokens calculé dynamiquement à partir du `num_ctx` du profil matériel actif (`42%` max de `num_ctx`, borne `240–1 800` tokens).
  - Ne fabrique **jamais** de `candidate_id` pour un CV externe et n'écrit rien dans PostgreSQL.

---

## 2. Formats documentaires pris en charge

| Format | Bibliothèque | Extraction | Sécurité |
| --- | --- | --- | --- |
| **PDF texte** | `pypdf` | Multi-pages (`max_pdf_pages=20`) | Signature `%PDF-`, rejet fichiers chiffrés/corrompus |
| **PDF scanné** | `pypdf` + `LocalImageOCR` (Tesseract) | OCR des images embarquées sur les pages sans texte (`max_ocr_pages=5`) | Même validation image + anti-décompression |
| **DOCX** | `python-docx` | Paragraphes et tableaux | Signature ZIP `PK`, `word/document.xml` requis, rejet `vbaProject.bin` (macros) |
| **TXT** | stdlib Python | UTF-8 / CP1252 / Latin-1 | Rejet des données binaires (`\x00`) |
| **PNG / JPG / JPEG / WEBP** | Pillow + Tesseract OCR | Extraction locale en mémoire | Signature magique + pixels max `16 MP` |
| **`.doc` / `.docm`** | Rejet explicite | Non supporté localement (sans exécution de macros) | Message d'erreur clair invitant à convertir en `.docx` ou `.pdf` |

- Endpoint unifié : **`POST /api/assistant/document/extract`** (taille max `10 Mo`, zéro fichier temporaire persistant, suivi MLflow `TalentFlow-C5-Documents` sans aucun texte ni PII).
- Interface React [Assistant.jsx](file:///c:/D-AYMANE/5IASD/PFA/TalentFlow-AI/frontend/src/pages/Assistant.jsx) : bouton de pièce jointe (`Paperclip`), aperçu image ou fiche document (type, pages, tokens estimés), zone d'édition avant envoi, bouton de retrait, enregistrement audio Faster-Whisper et lecture vocale TTS conservés.

---

## 3. Application réelle des profils Hardware-Aware (`RuntimePerformanceManager`)

- Nouveau module thread-safe [runtime.py](file:///c:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/hardware/runtime.py) :
  - `PUT /api/assistant/hardware/profile` appelle `RuntimePerformanceManager.apply_profile(...)`, qui **reconstruit réellement** `agent.config`, `agent.llm_manager` (`ChatOllama`), `agent.bound_model`, `agent.agent_timeout_seconds`, `agent.interview_timeout_seconds` et met à jour `LocalAudioTranscriber` (avec déchargement des poids si le device/compute_type/threads change) ainsi que les variables d'environnement synchronisées pour `InterviewLLMService` et `http_adapter`.
  - Protection d'autorisation : si `ASSISTANT_ADMIN_TOKEN` est défini, le changement de profil serveur exige `Authorization: Bearer <token>` (`403 Forbidden` sinon).
  - Hiérarchie des timeouts respectée **y compris en mode `ECO`** :
    - `ECO` : Ollama `360 s` < HTTP `380 s` < Agent `420 s` < Proxy Vite **`450 s`** (`450000 ms` dans [vite.config.js](file:///c:/D-AYMANE/5IASD/PFA/TalentFlow-AI/frontend/vite.config.js)).
    - `BALANCED` : Ollama `300 s` < HTTP `320 s` < Agent `360 s` < Proxy Vite `450 s`.
    - `PERFORMANCE` (CPU-only) : fallback sécurisé vers `BALANCED` avec `fallback_reason` explicite.

---

## 4. Fichiers créés / modifiés

- **Créés** :
  - `src/hardware/runtime.py`
  - `src/assistant/documents/__init__.py`
  - `src/assistant/documents/context_manager.py`
  - `src/assistant/documents/extractor.py`
  - `tests/c5/test_documents_and_runtime.py`
  - `reports/c5/C5_DOCUMENT_MULTIMODAL_INTEGRATION_REPORT.md`
- **Modifiés** :
  - `src/hardware/__init__.py`
  - `src/assistant/audio/transcriber.py`
  - `src/assistant/agent.py`
  - `backend/routers/assistant.py`
  - `mlops/config.py`, `mlops/tracking.py`
  - `frontend/vite.config.js`, `frontend/src/services/api.js`, `frontend/src/pages/Assistant.jsx`
  - `scripts/c5_hardware_benchmark.py`
  - `requirements.txt` (`pypdf`, `python-docx`)

---

## 5. Résultats de validation

- **Tests C5 (`pytest tests/c5/ -q`)** : **`195 passed in 58.57s`** (`188` existants + `7` nouveaux tests `RuntimePerformanceManager`, `ASSISTANT_ADMIN_TOKEN`, `ECO` timeouts, >2 000 car. OCR, PDF/DOCX/TXT, rejet `.doc`/`.docm`/macros, confidentialité MLflow).
- **Frontend** : `npm run lint` → **`0` erreur (`3` warnings non bloquants)** ; `npm run build` → **`built in 578ms`**.
- **Benchmark d'inférence réel (`scripts/c5_hardware_benchmark.py --warmup-runs 2`)** :
  - **MLflow Run ID** : **`0388087e51f34205bcd89eedaf3240c1`** (`TalentFlow-C5-Hardware-Performance`, `INFERENCE_EXECUTED=True`)
  - **`ECO`** : `success=1.0`, `P50=22.037 s`, `P95=60.598 s`, `warm_P50=18.052 s`, `3.95 tok/s`, `load=47.817 s`
  - **`BALANCED`** : `success=1.0`, `P50=20.875 s`, `P95=36.777 s`, `warm_P50=19.204 s`, `3.35 tok/s`, `load=14.804 s`
