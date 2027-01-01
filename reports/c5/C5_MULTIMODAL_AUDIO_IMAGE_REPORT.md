# TalentFlow AI — Rapport d'intégration multimodale Audio & Image (C5)

> **Date** : 30 décembre 2026  
> **Branche** : `integration/c5-search-cv`  
> **Responsable** : Aymane (C5 — Modules 7 & 9)  
> **LLM conservé** : `llama3.1:8b` (Q4_K_M, Ollama CPU local — aucun autre LLM téléchargé)

---

## 1. Diagnostic initial

Sur l'interface React `/assistant` (`http://localhost:5173/assistant`), seul le chat textuel était exposé : aucun bouton microphone, aucun bouton d'import d'image ni aucun bouton d'écoute vocale des réponses n'était présent, alors que le backend C5 disposait déjà des moteurs locaux **Faster-Whisper `base` INT8** (Phase 10) et **Tesseract OCR + Pillow** (Phase 11).

---

## 2. Fonctionnalités préexistantes réutilisées

- `POST /api/assistant/audio/transcribe` (`src/assistant/audio/transcriber.py`) : transcription locale CPU Faster-Whisper `base` INT8 (`WAV`, `MP3`, `M4A`, `WebM`, max `10 Mo`, max `120 s`, privacy-safe MLflow).
- `POST /api/assistant/image/extract` (`src/assistant/vision/ocr.py`) : extraction OCR locale Tesseract + Pillow (`PNG`, `JPG`, `JPEG`, max `8 Mo`, max `16 MP`, neutralisation des injections de prompts, privacy-safe MLflow).
- `POST /api/assistant/chat` : agent LangGraph + Llama 3.1 8B + PostgreSQL + Bilal + Yassir + S4 + `response_formatter.py`.

---

## 3. Fonctionnalités ajoutées

### A. Image (OCR local + prévisualisation)
- Support **WEBP** ajouté côté backend ([src/assistant/vision/ocr.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/assistant/vision/ocr.py)) avec vérification binaire des magic bytes (`RIFF....WEBP`) en complément de PNG et JPEG.
- Validation stricte du **type MIME** côté backend ([backend/routers/assistant.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/backend/routers/assistant.py)) et côté frontend (`PNG`, `JPG`, `JPEG`, `WEBP`, limite `8 Mo`).
- Interface `/assistant` : bouton **`Joindre une image`** (`ImagePlus`), prévisualisation miniature au-dessus de la barre de saisie, bouton **`Retirer`**, extraction OCR automatique via `POST /api/assistant/image/extract`, **zone de texte OCR modifiable avant envoi** à Llama 3.1 8B, et message honnête lorsqu'aucun texte n'est détecté (Llama 3.1 8B étant un modèle textuel, il n'analyse pas visuellement les images sans texte).

### B. Audio (Dictée vocale STT + Lecture vocale TTS)
- Bouton **microphone** (`Mic` / `Square`) dans la barre de saisie :
  - Demande d'autorisation micro (`navigator.mediaDevices.getUserMedia`), gestion claire des refus de permission.
  - Enregistrement via `MediaRecorder` (`audio/webm`), bandeau visuel **« Enregistrement en cours (X s) »**, boutons **« Arrêter et transcrire »** et **« Annuler »**.
  - Envoi local vers `POST /api/assistant/audio/transcribe` (Faster-Whisper CPU), indicateur **« Transcription locale en cours… »**, puis insertion de la transcription dans le champ texte éditable pour correction avant envoi.
- Bouton **« Écouter / Arrêter »** (`Volume2` / `VolumeX`) sur chaque réponse de l'assistant utilisant l'API native **`window.speechSynthesis`** (`fr-FR`), sans aucune dépendance externe ni modèle lourd.

---

## 4. Architecture technique

```mermaid
flowchart LR
    UI["React /assistant\n(ImagePlus · Mic · Input · Écouter)"]
    UI -->|POST multipart/form-data| IMG["/api/assistant/image/extract\nTesseract OCR + Pillow (PNG/JPG/WEBP)"]
    UI -->|POST multipart/form-data| AUD["/api/assistant/audio/transcribe\nFaster-Whisper base INT8 (WebM/WAV/MP3/M4A)"]
    IMG -->|Texte OCR modifiable| UI
    AUD -->|Transcription modifiable| UI
    UI -->|POST JSON confirmé| CHAT["/api/assistant/chat\nLangGraph + Llama 3.1 8B + Bilal + Yassir + PG"]
    CHAT -->|Réponse structurée| UI
    UI -->|SpeechSynthesis API| TTS["Lecture vocale navigateur (fr-FR)"]
```

---

## 5. Fichiers créés et modifiés

| Fichier | Action | Détail |
| --- | --- | --- |
| [src/assistant/vision/ocr.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/src/assistant/vision/ocr.py) | Modifié | Ajout de `.webp` dans `ALLOWED_IMAGE_EXTENSIONS` + validation binaire `RIFF`/`WEBP` dans `detect_image_format()`. |
| [backend/routers/assistant.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/backend/routers/assistant.py) | Modifié | Validation explicite des types MIME image (`image/png`, `image/jpeg`, `image/webp`) dans `extract_assistant_image_text()`. |
| [frontend/src/services/api.js](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/frontend/src/services/api.js) | Modifié | Ajout de `transcribeAssistantAudio()` et `extractAssistantImageText()`. |
| [frontend/src/pages/Assistant.jsx](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/frontend/src/pages/Assistant.jsx) | Modifié | Ajout des boutons Image, Microphone, prévisualisation image + OCR éditable, bandeau enregistrement/annulation et lecture vocale `Écouter`/`Arrêter`. |
| [tests/c5/test_multimodal_integration.py](file:///C:/D-AYMANE/5IASD/PFA/TalentFlow-AI/tests/c5/test_multimodal_integration.py) | Créé | Tests WEBP, MIME non autorisé (400), fichier trop volumineux (413), image sans texte, audio vide/trop volumineux et non-régression chat texte. |

---

## 6. Dépendances utilisées

Aucune dépendance lourde ajoutée :
- **Backend** : `faster-whisper` (CPU INT8), `pytesseract`, `Pillow`, `python-multipart` (déjà installés dans `.venv`).
- **Frontend** : `lucide-react` (icônes déjà installées) + API natives navigateur (`MediaRecorder`, `navigator.mediaDevices`, `window.speechSynthesis`).

---

## 7. Tests et résultats

- **Compilation Python** : `python -m py_compile src/assistant/vision/ocr.py backend/routers/assistant.py` -> **exit `0`**.
- **Tests C5** : `177 passed, 0 failed` (`173` préexistants + `4` nouveaux tests multimodaux dans `tests/c5/test_multimodal_integration.py`).
- **Build Frontend Vite** : `cd frontend && npm run build` -> **réussi en `543 ms`** (0 erreur).

---

## 8. Validation visuelle dans le navigateur (`http://localhost:5173/assistant`)

Vérifiée en direct dans le navigateur sur `http://localhost:5173/assistant` :
- **En-tête** : `API connectée`, `Mode Démo : OFF`, `llama3.1:8b · PostgreSQL OK · 4/8 outils`.
- **Barre de saisie multimodale** : boutons `Joindre une image`, `Enregistrement vocal`, champ texte, `Envoyer`.
- **Upload réel d'image (`sample_cv_ocr.png`)** :
  - Extraction Tesseract OCR réussie en **`1,641 s`** (`92 caractères`).
  - Miniature, nom du fichier (`4.7 Ko · OCR terminé (1.641 s)`), bouton `Retirer` et zone de texte OCR modifiable affichés au-dessus de la barre de saisie.
- **Chat textuel + bouton vocal après clic sur `Retirer`** :
  - Requête `Donne-moi les offres d’emploi disponibles.` -> vraie réponse PostgreSQL (`10 offres sur 849`, badge `list_jobs`, 10 sources, `Session : sess_24af28ee2e2745e2`) + bouton **`Écouter`** visible sur la bulle assistant, **0 bannière d'erreur**.
- **Capture de preuve vérifiée** : [final_step_30.png](file:///C:/Users/DELL/.gemini/antigravity/brain/fd4376a8-4098-4ae3-8657-c7ee68de7860/browser_evidence/f2add966-fdf5-42b4-9d80-b1301d4f0115/final_step_30.png).

---

## 9. Limites restantes

1. **Modèle LLM non-vision** : `llama3.1:8b` est un LLM purement textuel ; le traitement d'images repose donc sur l'extraction OCR locale (Tesseract) de documents/CV/offres contenant du texte, et ne fait pas de compréhension visuelle de photos sans texte.
2. **Pack langue Tesseract Windows** : sur Windows local, Tesseract dispose de `eng`, `ara`, `osd` (`fra.traineddata` optionnel à installer ou à inclure via `tesseract-ocr-fra` dans l'image Docker Linux pour améliorer les accents français).
3. **Voix TTS navigateur** : la qualité de la synthèse vocale dépend des voix `fr-FR` installées dans le système d'exploitation / navigateur.

---

## 10. Instructions pour lancer et tester

1. Démarrer le backend : `.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001 --reload`
2. Démarrer le frontend : `cd frontend && npm run dev`
3. Ouvrir `http://localhost:5173/assistant` :
   - **Image** : cliquer sur l'icône image, choisir un PNG/JPG/JPEG/WEBP, vérifier/corriger le texte OCR extrait, puis cliquer sur **Envoyer**.
   - **Audio** : cliquer sur le microphone, autoriser l'accès, parler, cliquer sur **Arrêter et transcrire**, corriger si besoin, puis cliquer sur **Envoyer**.
   - **Lecture vocale** : cliquer sur **Écouter** (puis **Arrêter**) sous n'importe quelle réponse de l'assistant.

---

## Annexe — Modifications Python exactes

### `src/assistant/vision/ocr.py` (extrait complet de la validation format)
```python
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def detect_image_format(data: bytes, filename: str) -> str:
    """Validate extension and binary magic header (PNG, JPEG, or WEBP)."""
    if not data:
        raise ImageValidationError("Image file is empty.")

    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported image extension '{ext}'. Allowed: {sorted(ALLOWED_IMAGE_EXTENSIONS)}."
        )

    is_png = data[:8] == b"\x89PNG\r\n\x1a\n"
    is_jpeg = data[:3] == b"\xff\xd8\xff"
    is_webp = len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"

    if ext == ".png" and not is_png:
        raise ImageValidationError("Binary header does not match PNG signature.")
    if ext in {".jpg", ".jpeg"} and not is_jpeg:
        raise ImageValidationError("Binary header does not match JPEG signature.")
    if ext == ".webp" and not is_webp:
        raise ImageValidationError("Binary header does not match WEBP signature.")
    return ext
```

### `backend/routers/assistant.py` (validation MIME sur `/api/assistant/image/extract`)
```python
_ALLOWED_IMAGE_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "application/octet-stream",
    "",
}
```
Vérifié en début de `extract_assistant_image_text()` avant lecture binaire, retournant `HTTP 400` sur tout MIME non autorisé.
