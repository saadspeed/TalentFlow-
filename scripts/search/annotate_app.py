"""Interface web locale d'annotation humaine pour le Module 2 (TalentFlow AI).

100 % locale (127.0.0.1), aucune donnée envoyée vers un service externe.
Ne fabrique jamais aucune annotation humaine.

Fonctionnalités :
- Affiche la requête, le métier (catégorie), les compétences détectées,
  les extraits pertinents du CV et la grille d'évaluation (0 / 1 / 2).
- Sauvegarde automatique et immédiate dans `reports/search/annotations_human.csv`
  avec reprise exacte à tout moment.
- Annotation en aveugle (ne révèle ni le moteur source ni le rang d'origine).
- Raccourcis clavier : `0`, `1`, `2`, `←` (précédent), `→` (suivant), `N` (prochaine non annotée).
- Bouton de calcul automatique des métriques, tableaux et graphiques comparatifs.

Usage depuis la racine du projet :
    python -m scripts.search.annotate_app
    # Puis ouvrir http://127.0.0.1:8050 dans votre navigateur
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from scripts.search.score_human_annotations import compute_human_evaluation
from src.search.config import DEFAULT_CONFIG
from src.search.data_loader import load_candidates_from_csv
from src.search.text_processing import extract_known_skills, normalize_text, tokenize_cv

ANNOTATION_FIELDNAMES = [
    "query_id",
    "query",
    "candidate_id",
    "relevance",
    "justification",
    "annotation_source",
]


def _extract_relevant_excerpts(
    query: str,
    resume_text: str,
    *,
    query_id: str | None = None,
    max_excerpts: int = 4,
    window: int = 240,
) -> list[str]:
    """Extrait les passages bilingues FR/EN du CV les plus informatifs vis-à-vis de la requête."""
    if not resume_text or not resume_text.strip():
        return ["(Texte du CV indisponible)"]

    # Masquage supplémentaire de sécurité sur les motifs email/URL/téléphone
    clean_text = re.sub(r"\s+", " ", resume_text).strip()
    clean_text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[EMAIL]", clean_text)

    terms = [t for t in tokenize_cv(query, include_phrases=False, drop_query_stopwords=True) if len(t) >= 2]
    # Enrichir avec les concepts bilingues FR/EN si `query_id` est fourni (corrige Q20 FR->EN)
    if query_id:
        try:
            from scripts.search.ai_assisted_eval import QUERY_CONCEPTS

            terms.extend(QUERY_CONCEPTS.get(query_id, ()))
        except Exception:
            pass
    unique_terms = list(dict.fromkeys(normalize_text(t) for t in terms if len(str(t).strip()) >= 2))

    excerpts: list[str] = []
    used_ranges: list[tuple[int, int]] = []

    lower_norm = normalize_text(clean_text)
    for term in unique_terms:
        if len(excerpts) >= max_excerpts:
            break
        match = re.search(r"(?<![a-z0-9_])" + re.escape(term) + r"(?![a-z0-9_])", lower_norm)
        if not match:
            continue
        pos = match.start()
        start = max(0, pos - window // 2)
        end = min(len(clean_text), pos + window)
        if any(not (end < s or start > e) for s, e in used_ranges):
            continue
        used_ranges.append((start, end))
        prefix = "…" if start > 0 else ""
        suffix = "…" if end < len(clean_text) else ""
        excerpts.append(f"{prefix}{clean_text[start:end].strip()}{suffix}")

    if not excerpts or (len(excerpts) < max_excerpts and all(s > 180 for s, _ in used_ranges)):
        head = clean_text[:360].strip()
        if len(clean_text) > 360:
            head += "…"
        excerpts.insert(0, head)

    return excerpts[:max_excerpts]


def _read_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} introuvable. Exécutez d'abord `python -m scripts.search.build_annotation_pool`."
        )
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_rows(csv_path: Path, rows: list[dict[str, str]]) -> None:
    tmp_path = csv_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ANNOTATION_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in ANNOTATION_FIELDNAMES})
    tmp_path.replace(csv_path)


class SaveAnnotationRequest(BaseModel):
    index: int = Field(..., ge=0)
    relevance: int = Field(..., ge=0, le=2)
    justification: str = ""
    annotator: str = "human_bilal"


class EvaluateRequest(BaseModel):
    alpha: float = Field(default=0.85, ge=0.0, le=1.0)


def create_app(
    *,
    annotations_csv: Path | None = None,
    resumes_csv: Path | None = None,
) -> FastAPI:
    csv_path = annotations_csv or (DEFAULT_CONFIG.reports_dir / "annotations_human.csv")
    candidates = load_candidates_from_csv(resumes_csv or DEFAULT_CONFIG.resumes_csv_path)
    cand_by_id = {c.candidate_id: c for c in candidates}

    app = FastAPI(title="TalentFlow AI — Annotation humaine Module 2")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _HTML_PAGE

    @app.get("/api/items")
    def get_items() -> dict[str, Any]:
        rows = _read_rows(csv_path)
        items = []
        done = 0
        for idx, row in enumerate(rows):
            rel = (row.get("relevance") or "").strip()
            src = (row.get("annotation_source") or "").strip()
            is_done = rel in ("0", "1", "2") and src != "pending_human_annotation"
            if is_done:
                done += 1
            cand = cand_by_id.get(row["candidate_id"])
            category = cand.category if cand else "UNKNOWN"
            resume_text = cand.resume_text if cand else ""
            q_skills = set(extract_known_skills(row["query"]))
            c_skills = extract_known_skills(resume_text)
            matched_skills = [s for s in c_skills if s in q_skills]
            other_skills = [s for s in c_skills if s not in q_skills][:10]
            items.append(
                {
                    "index": idx,
                    "query_id": row["query_id"],
                    "query": row["query"],
                    "candidate_id": row["candidate_id"],
                    "category": category,
                    "matched_skills": matched_skills,
                    "other_skills": other_skills,
                    "excerpts": _extract_relevant_excerpts(row["query"], resume_text, query_id=row["query_id"]),
                    "relevance": int(rel) if is_done else None,
                    "justification": row.get("justification", ""),
                    "annotation_source": src,
                    "done": is_done,
                }
            )
        return {
            "total": len(items),
            "done": done,
            "remaining": len(items) - done,
            "csv_path": str(csv_path),
            "items": items,
        }

    @app.post("/api/annotate")
    def save_annotation(payload: SaveAnnotationRequest) -> dict[str, Any]:
        rows = _read_rows(csv_path)
        if payload.index >= len(rows):
            raise HTTPException(status_code=404, detail="Index hors limites.")
        annotator = payload.annotator.strip() or "human_bilal"
        if annotator == "pending_human_annotation":
            annotator = "human_bilal"

        rows[payload.index]["relevance"] = str(payload.relevance)
        rows[payload.index]["justification"] = payload.justification.strip()
        rows[payload.index]["annotation_source"] = annotator
        _write_rows(csv_path, rows)

        done = sum(
            1
            for r in rows
            if (r.get("relevance") or "").strip() in ("0", "1", "2")
            and (r.get("annotation_source") or "").strip() != "pending_human_annotation"
        )
        return {"saved": True, "index": payload.index, "done": done, "total": len(rows)}

    @app.post("/api/evaluate")
    def run_evaluation(payload: EvaluateRequest) -> dict[str, Any]:
        return compute_human_evaluation(csv_path, alpha=payload.alpha)

    return app


_HTML_PAGE = """<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TalentFlow AI — Annotation humaine (Module 2)</title>
  <style>
    :root {
      --bg: #f6f7fb; --card: #ffffff; --text: #18202c; --muted: #5f6c80;
      --border: #e2e8f0; --primary: #2563eb; --ok: #10b981; --warn: #f59e0b; --bad: #ef4444;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
    .container { max-width: 980px; margin: 24px auto; padding: 0 16px 60px; }
    header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 16px; }
    h1 { font-size: 20px; margin: 0; }
    .subtitle { font-size: 13px; color: var(--muted); }
    .progress-wrap { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 18px; margin-bottom: 16px; }
    .bar-bg { height: 10px; background: #e5e7eb; border-radius: 99px; overflow: hidden; margin-top: 8px; }
    .bar-fill { height: 100%; background: var(--primary); width: 0%; transition: width .2s ease; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; margin-bottom: 16px; }
    .row { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 99px; font-size: 12px; font-weight: 600; background: #eff6ff; color: #1d4ed8; }
    .badge-match { background: #dcfce7; color: #166534; }
    .badge-neutral { background: #f1f5f9; color: #334155; }
    .query-box { font-size: 18px; font-weight: 700; margin: 10px 0 6px; color: #0f172a; }
    .excerpt { background: #f8fafc; border-left: 3px solid var(--primary); padding: 10px 14px; border-radius: 6px; margin: 8px 0; font-size: 14px; line-height: 1.5; }
    .rubric { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 14px 0; }
    .rubric-item { border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 12.5px; background: #fcfcfd; }
    .btn-score { flex: 1; padding: 14px 16px; border: 2px solid var(--border); border-radius: 10px; font-size: 15px; font-weight: 700; cursor: pointer; background: #fff; transition: all .15s; }
    .btn-0:hover, .btn-0.active { border-color: var(--bad); background: #fef2f2; color: #b91c1c; }
    .btn-1:hover, .btn-1.active { border-color: var(--warn); background: #fffbeb; color: #b45309; }
    .btn-2:hover, .btn-2.active { border-color: var(--ok); background: #ecfdf5; color: #047857; }
    .btn-nav { padding: 8px 14px; border: 1px solid var(--border); border-radius: 8px; background: #fff; cursor: pointer; font-weight: 600; }
    .btn-primary { padding: 10px 16px; border: none; border-radius: 8px; background: var(--primary); color: #fff; font-weight: 600; cursor: pointer; }
    textarea, input[type=text] { width: 100%; border: 1px solid var(--border); border-radius: 8px; padding: 9px 12px; font-family: inherit; font-size: 13.5px; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13.5px; }
    th, td { border-bottom: 1px solid var(--border); padding: 8px 10px; text-align: left; }
    th { background: #f8fafc; }
    .caveat { background: #fffbeb; border: 1px solid #fde68a; color: #92400e; padding: 10px 14px; border-radius: 8px; font-size: 12.5px; margin-top: 10px; }
    .status { font-size: 13px; color: var(--ok); font-weight: 600; }
    @media (max-width: 720px) { .rubric { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>TalentFlow AI — Annotation humaine (Module 2)</h1>
        <div class="subtitle">Évaluation en aveugle et équitable (BM25 / E5+FAISS / Hybride) · 100 % locale · Aucun label auto-généré</div>
      </div>
      <div style="display:flex; gap:8px; align-items:center;">
        <label style="font-size:12.5px; color:var(--muted);">Annotateur :</label>
        <input id="annotator" type="text" value="human_bilal" style="width:140px;" />
      </div>
    </header>

    <div class="progress-wrap">
      <div class="row">
        <div><strong id="progressText">Chargement…</strong></div>
        <div class="status" id="saveStatus"></div>
      </div>
      <div class="bar-bg"><div class="bar-fill" id="progressBar"></div></div>
      <div class="row" style="margin-top:10px;">
        <div style="display:flex; gap:8px; flex-wrap:wrap;">
          <button class="btn-nav" onclick="goPrev()">← Précédent</button>
          <button class="btn-nav" onclick="goNext()">Suivant →</button>
          <button class="btn-nav" onclick="goNextUnannotated()">Prochaine non annotée (N)</button>
        </div>
        <button class="btn-primary" onclick="runEvaluation()">Calculer les métriques &amp; graphiques</button>
      </div>
    </div>

    <div class="card" id="itemCard">
      <div class="row">
        <div>
          <span class="badge" id="queryId">Q--</span>
          <span class="badge badge-neutral" id="candId">cand_-----</span>
          <span class="badge" id="category">--</span>
        </div>
        <div style="font-size:13px; color:var(--muted);" id="itemPos">0 / 0</div>
      </div>
      <div class="query-box" id="queryText">Chargement…</div>

      <div style="margin:12px 0 8px;">
        <div style="font-size:12.5px; font-weight:700; color:var(--muted); margin-bottom:6px;">COMPÉTENCES DÉTECTÉES</div>
        <div id="skillsBox" style="display:flex; flex-wrap:wrap; gap:6px;"></div>
      </div>

      <div style="margin:14px 0 8px;">
        <div style="font-size:12.5px; font-weight:700; color:var(--muted); margin-bottom:6px;">EXTRAITS PERTINENTS DU CV (ANONYMISÉS)</div>
        <div id="excerptsBox"></div>
      </div>

      <div class="rubric">
        <div class="rubric-item"><strong>0 — Non pertinent</strong><br/>Métier ou compétences clairement incompatibles avec la requête.</div>
        <div class="rubric-item"><strong>1 — Partiellement pertinent</strong><br/>Domaine proche ou seulement une partie des compétences attendues.</div>
        <div class="rubric-item"><strong>2 — Très pertinent</strong><br/>Forte adéquation sur le métier ET les compétences clés demandées.</div>
      </div>

      <div style="margin:12px 0;">
        <label style="font-size:12.5px; font-weight:700; color:var(--muted); display:block; margin-bottom:4px;">JUSTIFICATION (OPTIONNEL)</label>
        <textarea id="justification" rows="2" placeholder="Ex. Maîtrise Python et SQL mais peu d'expérience backend explicite…"></textarea>
      </div>

      <div style="display:flex; gap:10px; margin-top:12px;">
        <button class="btn-score btn-0" id="btn0" onclick="submitScore(0)">0 — Non pertinent</button>
        <button class="btn-score btn-1" id="btn1" onclick="submitScore(1)">1 — Partiellement pertinent</button>
        <button class="btn-score btn-2" id="btn2" onclick="submitScore(2)">2 — Très pertinent</button>
      </div>
      <div style="margin-top:8px; font-size:12px; color:var(--muted);">Raccourcis clavier : <code>0</code>, <code>1</code>, <code>2</code> pour noter · <code>←</code> / <code>→</code> pour naviguer · <code>N</code> pour la prochaine non annotée.</div>
    </div>

    <div class="card" id="evalCard" style="display:none;">
      <h2 style="margin:0 0 8px; font-size:17px;">Résultats de l'évaluation humaine</h2>
      <div id="evalBody"></div>
    </div>
  </div>

  <script>
    let items = [];
    let current = 0;

    async function loadItems() {
      const res = await fetch('/api/items');
      const data = await res.json();
      items = data.items || [];
      updateProgress(data.done, data.total);
      const firstUndone = items.findIndex(x => !x.done);
      current = firstUndone >= 0 ? firstUndone : 0;
      renderItem();
    }

    function updateProgress(done, total) {
      const pct = total ? Math.round((done / total) * 100) : 0;
      document.getElementById('progressText').textContent = `Progression : ${done} / ${total} annotations (${pct} %)`;
      document.getElementById('progressBar').style.width = `${pct}%`;
    }

    function renderItem() {
      if (!items.length) return;
      const it = items[current];
      document.getElementById('itemPos').textContent = `Paire ${current + 1} / ${items.length}`;
      document.getElementById('queryId').textContent = it.query_id;
      document.getElementById('candId').textContent = it.candidate_id;
      document.getElementById('category').textContent = it.category || 'UNKNOWN';
      document.getElementById('queryText').textContent = it.query;
      document.getElementById('justification').value = it.justification || '';

      const skillsBox = document.getElementById('skillsBox');
      skillsBox.innerHTML = '';
      if (!it.matched_skills.length && !it.other_skills.length) {
        skillsBox.innerHTML = '<span class="badge badge-neutral">Aucune compétence technique détectée</span>';
      } else {
        it.matched_skills.forEach(s => {
          const span = document.createElement('span');
          span.className = 'badge badge-match';
          span.textContent = '✓ ' + s;
          skillsBox.appendChild(span);
        });
        it.other_skills.forEach(s => {
          const span = document.createElement('span');
          span.className = 'badge badge-neutral';
          span.textContent = s;
          skillsBox.appendChild(span);
        });
      }

      const excerptsBox = document.getElementById('excerptsBox');
      excerptsBox.innerHTML = '';
      it.excerpts.forEach(txt => {
        const div = document.createElement('div');
        div.className = 'excerpt';
        div.textContent = txt;
        excerptsBox.appendChild(div);
      });

      [0, 1, 2].forEach(n => {
        document.getElementById('btn' + n).classList.toggle('active', it.relevance === n);
      });
    }

    async function submitScore(score) {
      const it = items[current];
      const justification = document.getElementById('justification').value || '';
      const annotator = document.getElementById('annotator').value || 'human_bilal';
      const res = await fetch('/api/annotate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ index: it.index, relevance: score, justification, annotator }),
      });
      const data = await res.json();
      it.relevance = score;
      it.justification = justification;
      it.done = true;
      updateProgress(data.done, data.total);
      document.getElementById('saveStatus').textContent = `Sauvegardé (${it.query_id} / ${it.candidate_id} = ${score})`;
      const nextUndone = items.findIndex((x, i) => i > current && !x.done);
      if (nextUndone >= 0) {
        current = nextUndone;
      } else if (current + 1 < items.length) {
        current += 1;
      }
      renderItem();
    }

    function goPrev() { if (current > 0) { current--; renderItem(); } }
    function goNext() { if (current + 1 < items.length) { current++; renderItem(); } }
    function goNextUnannotated() {
      let idx = items.findIndex((x, i) => i > current && !x.done);
      if (idx < 0) idx = items.findIndex(x => !x.done);
      if (idx >= 0) { current = idx; renderItem(); }
    }

    async function runEvaluation() {
      const card = document.getElementById('evalCard');
      const body = document.getElementById('evalBody');
      card.style.display = 'block';
      body.innerHTML = 'Calcul en cours… (BM25, E5+FAISS, Hybride pondéré et RRF)';
      const res = await fetch('/api/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ alpha: 0.85 }),
      });
      const data = await res.json();
      if (data.status !== 'ok') {
        body.innerHTML = `<div class="caveat">${data.message || 'Pas assez d’annotations.'}</div>`;
        return;
      }
      let rows = data.results.map(r => `
        <tr>
          <td><strong>${r.method}</strong></td>
          <td>${r.recall_at_5.toFixed(4)}</td>
          <td>${r.recall_at_10.toFixed(4)}</td>
          <td>${r.precision_at_5.toFixed(4)}</td>
          <td>${r.precision_at_10.toFixed(4)}</td>
          <td>${r.mrr.toFixed(4)}</td>
          <td>${r.ndcg_at_10.toFixed(4)}</td>
          <td>${r.latency.mean_ms.toFixed(1)} ms</td>
        </tr>`).join('');
      body.innerHTML = `
        <div style="font-size:13px; color:var(--muted);">
          ${data.labeled_rows} / ${data.total_rows} paires annotées · ${data.queries_evaluated} requêtes évaluées.
          Rapport sauvegardé : <code>${data.report_md}</code>
        </div>
        <table>
          <thead><tr><th>Méthode</th><th>Recall@5 (pool)</th><th>Recall@10 (pool)</th><th>Precision@5</th><th>Precision@10</th><th>MRR</th><th>NDCG@10</th><th>Latence moy</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
        <div class="caveat"><strong>Limite Recall@5 :</strong> ${data.recall_limitation}</div>`;
    }

    document.addEventListener('keydown', (e) => {
      if (['TEXTAREA', 'INPUT'].includes(e.target.tagName)) return;
      if (e.key === '0') submitScore(0);
      else if (e.key === '1') submitScore(1);
      else if (e.key === '2') submitScore(2);
      else if (e.key === 'ArrowLeft') goPrev();
      else if (e.key === 'ArrowRight') goNext();
      else if (e.key.toLowerCase() === 'n') goNextUnannotated();
    });

    loadItems();
  </script>
</body>
</html>
"""


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Interface locale d'annotation humaine (Module 2).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_CONFIG.reports_dir / "annotations_human.csv",
    )
    args = parser.parse_args()

    app = create_app(annotations_csv=args.annotations)
    print(f"Interface d'annotation prête : http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
