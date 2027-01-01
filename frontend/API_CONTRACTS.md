# Contrats API attendus par le Frontend — TalentFlow AI

Ce document liste les endpoints backend / IA nécessaires pour connecter l'ensemble des modules de l'interface RH (`frontend/src/services/api.js`), en complément des routes existantes (`GET /health`, `GET /api/candidates`, `GET /api/jobs`).

---

## 1. Offres d'emploi — Création, détail et mise à jour ✅ Implémentés (`backend/routers/jobs.py`)

Endpoints actifs : `GET /api/jobs`, `GET /api/jobs/{job_id}`, `POST /api/jobs`, `PUT /api/jobs/{job_id}`, `PATCH /api/jobs/{job_id}/status`.

### `GET /api/jobs/{job_id}`
- **Utilité :** Afficher la description complète d'une offre dans le panneau de détail (`Jobs.jsx`).
- **Paramètres :** `job_id` (path).
- **Réponse attendue (200) :**
```json
{
  "job_id": "job_00001",
  "job_title": "Data Analyst",
  "company_name": "Acme Corp",
  "job_description": "Description complète...",
  "location": "Casablanca",
  "contract_type": "CDI",
  "status": "published"
}
```

### `POST /api/jobs`
- **Utilité :** Créer une nouvelle offre depuis le formulaire guidé.
- **Requête JSON :**
```json
{
  "job_title": "Développeur Backend Python",
  "company_name": "TalentFlow Corp",
  "job_description": "Description complète du poste...",
  "location": "Paris / Hybride",
  "contract_type": "CDI"
}
```
- **Réponse attendue (201) :**
```json
{
  "job_id": "job_00850",
  "job_title": "Développeur Backend Python",
  "company_name": "TalentFlow Corp",
  "status": "published"
}
```

### `PUT /api/jobs/{job_id}`
- **Utilité :** Modifier une offre existante.
- **Requête JSON :** Mêmes champs que `POST /api/jobs` (+ `status` optionnel : `published | closed | archived`).
- **Réponse attendue (200) :** `{ "job_id": "job_00850", "updated": true }`

---

## 2. Analyse CV — Fiche candidat enrichie

### `GET /api/candidates/{candidate_id}/analysis`
- **Utilité :** Afficher les compétences extraites, les compétences normalisées ESCO, l'expérience et la formation dans `Candidates.jsx`.
- **Réponse attendue (200) :**
```json
{
  "candidate_id": "cand_00001",
  "skills": ["Python", "SQL", "Docker"],
  "esco_normalized_skills": ["Python (computer programming)", "SQL"],
  "experience_years": 4,
  "education": ["Master Informatique"]
}
```

---

## 3. Recherche intelligente (NLP)

### `POST /api/search`
- **Requête JSON :**
```json
{
  "query": "Développeur Python avec SQL et expérience backend",
  "category": "INFORMATION_TECHNOLOGY",
  "limit": 20
}
```
- **Réponse attendue (200) :**
```json
{
  "query": "Développeur Python avec SQL et expérience backend",
  "total": 12,
  "results": [
    {
      "candidate_id": "cand_00142",
      "category": "INFORMATION_TECHNOLOGY",
      "relevance_score": 0.89,
      "explanation": "Correspondance sur Python, SQL et architecture backend.",
      "matched_skills": ["Python", "SQL", "FastAPI"]
    }
  ]
}
```

---

## 4. Matching candidat–offre

### `POST /api/matching`
- **Requête JSON :**
```json
{
  "job_id": "job_00001",
  "candidate_id": "cand_00142"
}
```
- **Réponse attendue (200) :**
```json
{
  "job_id": "job_00001",
  "candidate_id": "cand_00142",
  "score": 0.84,
  "matched_skills": ["Python", "SQL"],
  "missing_skills": ["Kubernetes"],
  "explanation": "Forte adéquation technique sur le socle backend."
}
```

---

## 5. Recommandations par offre

### `GET /api/recommendations/{job_id}?limit=10`
- **Réponse attendue (200) :**
```json
{
  "job_id": "job_00001",
  "recommendations": [
    {
      "rank": 1,
      "candidate_id": "cand_00084",
      "category": "INFORMATION_TECHNOLOGY",
      "score": 0.91,
      "matched_skills": ["Python", "PostgreSQL", "Docker"],
      "justification": "Profil aligné avec les compétences essentielles du poste."
    }
  ]
}
```

---

## 6. Génération d'entretiens IA ✅ Implémentés (`backend/routers/interviews.py`)

Endpoints actifs : `GET /api/interviews/health`, `POST /api/interviews/generate`, `GET /api/interviews`, `GET /api/interviews/{interview_id}`.

### `POST /api/interviews/generate`
- **Requête JSON :**
```json
{
  "job_id": "job_00001",
  "candidate_id": "cand_00084",
  "interview_type": "technique"
}
```
- **Réponse attendue (200) :**
```json
{
  "categories": [
    {
      "name": "Compétences techniques",
      "questions": [
        {
          "question": "Comment concevez-vous une API REST performante sous FastAPI ?",
          "evaluation_criteria": "Clarté sur la validation, les statuts HTTP et la gestion DB."
        }
      ]
    }
  ]
}
```

---

## 7. Assistant IA centralisé

### `POST /api/assistant/chat`
- **Requête JSON :**
```json
{
  "message": "Quels profils Python sont disponibles ?",
  "history": [
    { "role": "user", "content": "..." },
    { "role": "assistant", "content": "..." }
  ]
}
```
- **Réponse attendue (200) :**
```json
{
  "reply": "Voici les profils identifiés...",
  "sources": [{ "type": "candidate", "id": "cand_00142" }]
}
```

---

## 8. Suivi du recrutement (Pipeline) ✅ Implémentés (`backend/routers/tracking.py`)

Endpoints actifs : `GET /api/tracking`, `POST /api/tracking`, `GET /api/tracking/{application_id}`, `PATCH /api/tracking/{application_id}`, `GET /api/tracking/{application_id}/history`.

### `GET /api/tracking?job_id=job_00001`
- **Réponse attendue (200) :**
```json
{
  "applications": [
    {
      "application_id": "app_0001",
      "job_id": "job_00001",
      "candidate_id": "cand_00012",
      "stage": "prescreening",
      "updated_at": "2026-12-27T10:00:00Z"
    }
  ]
}
```

### `PATCH /api/tracking/{application_id}`
- **Requête JSON :** `{ "stage": "hr_interview" }` (`received | prescreening | hr_interview | tech_interview | decision`)
- **Réponse attendue (200) :** `{ "application_id": "app_0001", "stage": "hr_interview" }`
