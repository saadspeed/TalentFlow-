# TalentFlow AI — Contrats API Multimodaux (Phases 10 & 11 — C5)

Toutes les modalités (texte, voix, image) convergent vers le **même agent LangGraph** via `POST /api/assistant/chat`, après prévisualisation et confirmation humaine du texte extrait.

## 1. Transcription Audio — `POST /api/assistant/audio/transcribe`
- **Content-Type** : `multipart/form-data`
- **Headers** : `X-Recruiter-Id` (dev) / `Authorization: Bearer <token>` (production)
- **Champs** :
  - `file` *(requis)* : fichier `.wav`, `.mp3`, `.m4a` ou `.webm` (max `10 Mo`, max `120 s`, signature binaire vérifiée).
  - `language` *(optionnel)* : `"fr"` ou `"en"`.
- **Réponse `200 OK`** :
```json
{
  "text": "List the available job offers.",
  "normalized_text": "List the available job offers.",
  "detected_language": "en",
  "language_probability": 0.99,
  "duration_seconds": 2.839,
  "latency_seconds": 1.645,
  "real_time_factor": 0.918,
  "model_name": "faster-whisper-base",
  "compute_type": "int8",
  "requires_confirmation": true
}
```
- **Erreurs** : `400` (format/durée/signature invalide), `413` (> 10 Mo), `429` (file occupée), `503` (moteur STT indisponible).

## 2. Extraction OCR Image — `POST /api/assistant/image/extract`
- **Content-Type** : `multipart/form-data`
- **Headers** : `X-Recruiter-Id` (dev) / `Authorization: Bearer <token>` (production)
- **Champs** :
  - `file` *(requis)* : image `.png`, `.jpg` ou `.jpeg` (max `8 Mo`, max `16 MP`, signature binaire vérifiée).
- **Réponse `200 OK`** :
```json
{
  "extracted_text": "Job offer job_00001\nSales Specialist at Google",
  "sanitized_text": "Job offer job_00001\nSales Specialist at Google",
  "mean_confidence": 0.9443,
  "languages_used": "eng",
  "width": 900,
  "height": 220,
  "latency_seconds": 0.433,
  "injection_patterns_sanitized": 0,
  "engine_name": "tesseract-ocr",
  "requires_confirmation": true
}
```
- **Erreurs** : `400` (format/pixels/corrompu), `413` (> 8 Mo), `429` (file occupée), `503` (Tesseract indisponible).

## 3. Intégration recommandée dans `frontend/src/pages/Assistant.jsx` (à coordonner avec Saad)
1. Bouton micro / import audio → `POST /api/assistant/audio/transcribe` → pré-remplir le champ de saisie avec `normalized_text` (bandeau « Vérifiez et confirmez la transcription »).
2. Bouton import image → `POST /api/assistant/image/extract` → pré-remplir / prévisualiser `sanitized_text` avec badge de confiance `mean_confidence` et alerte si `injection_patterns_sanitized > 0`.
3. Envoi confirmé par le recruteur → `POST /api/assistant/chat` avec `message` et `session_id`.
