"""Interface web locale en aveugle pour la validation humaine des 15 paires.

Garanties :
- Lit exclusivement `reports/search/human_validation_sample_15.csv`.
- **MASQUE strictement** `ai_relevance` et `ai_justification` pendant l'annotation
  (non transmis au navigateur avant le clic sur « Calculer l'accord »).
- Sauvegarde automatique immédiate à chaque clic (`0`, `1`, `2`).
- Calcule le taux d'accord exact et le Kappa de Cohen pondéré en fin de session.
- 100 % local (`127.0.0.1`), aucun envoi externe.

Usage :
    python -m scripts.search.audit_app
    # Puis ouvrir http://127.0.0.1:8051
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from scripts.search.annotate_app import _extract_relevant_excerpts
from scripts.search.compute_agreement import compute_human_ai_agreement
from src.search.config import DEFAULT_CONFIG
from src.search.data_loader import load_candidates_from_csv
from src.search.text_processing import extract_known_skills

SAMPLE_FIELDNAMES = [
    "query_id",
    "language",
    "query",
    "candidate_id",
    "category",
    "ai_relevance",
    "ai_justification",
    "human_relevance",
    "human_justification",
    "annotation_source",
]


def _read_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} introuvable. Exécutez d'abord `python -m scripts.search.ai_assisted_eval`."
        )
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_rows(csv_path: Path, rows: list[dict[str, str]]) -> None:
    tmp_path = csv_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SAMPLE_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in SAMPLE_FIELDNAMES})
    tmp_path.replace(csv_path)


class SaveAuditRequest(BaseModel):
    index: int = Field(..., ge=0)
    human_relevance: int = Field(..., ge=0, le=2)
    human_justification: str = ""
    annotator: str = "human_bilal"


def create_audit_app(
    *,
    sample_csv: Path | None = None,
    resumes_csv: Path | None = None,
) -> FastAPI:
    csv_path = sample_csv or (DEFAULT_CONFIG.reports_dir / "human_validation_sample_15.csv")
    candidates = load_candidates_from_csv(resumes_csv or DEFAULT_CONFIG.resumes_csv_path)
    cand_by_id = {c.candidate_id: c for c in candidates}

    app = FastAPI(title="TalentFlow AI — Audit humain en aveugle (15 paires)")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _AUDIT_HTML

    @app.get("/api/items")
    def get_items() -> dict[str, Any]:
        """Retourne les 15 paires SANS exposer `ai_relevance` ni `ai_justification`."""
        rows = _read_rows(csv_path)
        items = []
        done = 0
        for idx, row in enumerate(rows):
            raw_h = (row.get("human_relevance") or "").strip()
            src = (row.get("annotation_source") or "").strip()
            is_done = raw_h in ("0", "1", "2") and src != "pending_human_audit"
            if is_done:
                done += 1
            cand = cand_by_id.get(row["candidate_id"])
            category = cand.category if cand else row.get("category", "UNKNOWN")
            resume_text = cand.resume_text if cand else ""
            q_skills = set(extract_known_skills(row["query"]))
            c_skills = extract_known_skills(resume_text)
            matched_skills = [s for s in c_skills if s in q_skills]
            other_skills = [s for s in c_skills if s not in q_skills][:10]

            items.append(
                {
                    "index": idx,
                    "query_id": row["query_id"],
                    "language": row.get("language", ""),
                    "query": row["query"],
                    "candidate_id": row["candidate_id"],
                    "category": category,
                    "matched_skills": matched_skills,
                    "other_skills": other_skills,
                    "excerpts": _extract_relevant_excerpts(row["query"], resume_text, query_id=row["query_id"]),
                    "human_relevance": int(raw_h) if is_done else None,
                    "human_justification": row.get("human_justification", ""),
                    "done": is_done,
                    # IMPORTANT : aucune note ni justification IA n'est transmise ici !
                }
            )
        return {
            "total": len(items),
            "done": done,
            "remaining": len(items) - done,
            "items": items,
        }

    @app.post("/api/annotate")
    def save_audit(payload: SaveAuditRequest) -> dict[str, Any]:
        rows = _read_rows(csv_path)
        if payload.index >= len(rows):
            raise HTTPException(status_code=404, detail="Index hors limites.")
        annotator = payload.annotator.strip() or "human_bilal"
        if annotator == "pending_human_audit":
            annotator = "human_bilal"

        rows[payload.index]["human_relevance"] = str(payload.human_relevance)
        rows[payload.index]["human_justification"] = payload.human_justification.strip()
        rows[payload.index]["annotation_source"] = annotator
        _write_rows(csv_path, rows)

        done = sum(
            1
            for r in rows
            if (r.get("human_relevance") or "").strip() in ("0", "1", "2")
            and (r.get("annotation_source") or "").strip() != "pending_human_audit"
        )
        return {"saved": True, "index": payload.index, "done": done, "total": len(rows)}

    @app.post("/api/agreement")
    def get_agreement() -> dict[str, Any]:
        # Empêcher la révélation des notes IA avant la finalisation complète des 15 validations
        rows = _read_rows(csv_path)
        done = sum(
            1
            for r in rows
            if (r.get("human_relevance") or "").strip() in ("0", "1", "2")
            and (r.get("annotation_source") or "").strip() != "pending_human_audit"
        )
        if done < len(rows):
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Audit en aveugle verrouillé : {done}/{len(rows)} paires annotées. "
                    "Terminez toutes les annotations avant de révéler l'accord humain / IA."
                ),
            )
        return compute_human_ai_agreement(csv_path)

    return app


_AUDIT_HTML = """<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TalentFlow AI — Validation humaine en aveugle (15 paires)</title>
  <style>
    :root {
      --bg: #f6f7fb; --card: #ffffff; --text: #18202c; --muted: #5f6c80;
      --border: #e2e8f0; --primary: #2563eb; --ok: #10b981; --warn: #f59e0b; --bad: #ef4444;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
    .container { max-width: 960px; margin: 24px auto; padding: 0 16px 60px; }
    header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 16px; }
    h1 { font-size: 20px; margin: 0; }
    .subtitle { font-size: 13px; color: var(--muted); }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; margin-bottom: 16px; }
    .row { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
    .bar-bg { height: 10px; background: #e5e7eb; border-radius: 99px; overflow: hidden; margin-top: 8px; }
    .bar-fill { height: 100%; background: var(--primary); width: 0%; transition: width .2s ease; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 99px; font-size: 12px; font-weight: 600; background: #eff6ff; color: #1d4ed8; }
    .badge-match { background: #dcfce7; color: #166534; }
    .badge-neutral { background: #f1f5f9; color: #334155; }
    .badge-blind { background: #fef3c7; color: #92400e; }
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
    .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 12px 0; }
    .kpi { border: 1px solid var(--border); border-radius: 8px; padding: 10px; text-align: center; background: #f8fafc; }
    .kpi strong { display: block; font-size: 20px; color: var(--primary); }
    @media (max-width: 720px) { .rubric, .kpis { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Validation humaine en aveugle — 15 paires (Module 2)</h1>
        <div class="subtitle"><span class="badge badge-blind">Mode aveugle</span> Les notes automatiques sont strictement masquées pendant votre évaluation.</div>
      </div>
      <div style="display:flex; gap:8px; align-items:center;">
        <label style="font-size:12.5px; color:var(--muted);">Annotateur :</label>
        <input id="annotator" type="text" value="human_bilal" style="width:140px;" />
      </div>
    </header>

    <div class="card">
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
        <button class="btn-primary" onclick="computeAgreement()">Calculer l'accord &amp; Kappa</button>
      </div>
    </div>

    <div class="card">
      <div class="row">
        <div>
          <span class="badge" id="queryId">Q--</span>
          <span class="badge badge-neutral" id="candId">cand_-----</span>
          <span class="badge" id="category">--</span>
        </div>
        <div style="font-size:13px; color:var(--muted);" id="itemPos">0 / 15</div>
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
        <div class="rubric-item"><strong>0 — Non pertinent</strong><br/>Métier ou compétences incompatibles avec la requête.</div>
        <div class="rubric-item"><strong>1 — Partiellement pertinent</strong><br/>Domaine proche ou partie des compétences attendues.</div>
        <div class="rubric-item"><strong>2 — Très pertinent</strong><br/>Forte adéquation métier + compétences clés demandées.</div>
      </div>

      <div style="margin:12px 0;">
        <label style="font-size:12.5px; font-weight:700; color:var(--muted); display:block; margin-bottom:4px;">JUSTIFICATION (OPTIONNEL)</label>
        <textarea id="justification" rows="2" placeholder="Votre justification rapide…"></textarea>
      </div>

      <div style="display:flex; gap:10px; margin-top:12px;">
        <button class="btn-score btn-0" id="btn0" onclick="submitScore(0)">0 — Non pertinent</button>
        <button class="btn-score btn-1" id="btn1" onclick="submitScore(1)">1 — Partiellement pertinent</button>
        <button class="btn-score btn-2" id="btn2" onclick="submitScore(2)">2 — Très pertinent</button>
      </div>
      <div style="margin-top:8px; font-size:12px; color:var(--muted);">Raccourcis : <code>0</code>, <code>1</code>, <code>2</code> · <code>←</code> / <code>→</code> · <code>N</code></div>
    </div>

    <div class="card" id="agreeCard" style="display:none;">
      <h2 style="margin:0 0 8px; font-size:17px;">Accord Humain / Automatique &amp; Kappa de Cohen pondéré</h2>
      <div id="agreeBody"></div>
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
      if (data.done === data.total && data.total > 0) computeAgreement();
    }

    function updateProgress(done, total) {
      const pct = total ? Math.round((done / total) * 100) : 0;
      document.getElementById('progressText').textContent = `Progression : ${done} / ${total} paires validées (${pct} %)`;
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
      document.getElementById('justification').value = it.human_justification || '';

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
        document.getElementById('btn' + n).classList.toggle('active', it.human_relevance === n);
      });
    }

    async function submitScore(score) {
      const it = items[current];
      const human_justification = document.getElementById('justification').value || '';
      const annotator = document.getElementById('annotator').value || 'human_bilal';
      const res = await fetch('/api/annotate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ index: it.index, human_relevance: score, human_justification, annotator }),
      });
      const data = await res.json();
      it.human_relevance = score;
      it.human_justification = human_justification;
      it.done = true;
      updateProgress(data.done, data.total);
      document.getElementById('saveStatus').textContent = `Sauvegardé (${it.query_id} / ${it.candidate_id} = ${score})`;
      if (data.done === data.total) {
        computeAgreement();
        renderItem();
        return;
      }
      const nextUndone = items.findIndex((x, i) => i > current && !x.done);
      if (nextUndone >= 0) current = nextUndone;
      else if (current + 1 < items.length) current += 1;
      renderItem();
    }

    function goPrev() { if (current > 0) { current--; renderItem(); } }
    function goNext() { if (current + 1 < items.length) { current++; renderItem(); } }
    function goNextUnannotated() {
      let idx = items.findIndex((x, i) => i > current && !x.done);
      if (idx < 0) idx = items.findIndex(x => !x.done);
      if (idx >= 0) { current = idx; renderItem(); }
    }

    async function computeAgreement() {
      const card = document.getElementById('agreeCard');
      const body = document.getElementById('agreeBody');
      card.style.display = 'block';
      body.innerHTML = 'Calcul en cours…';
      const res = await fetch('/api/agreement', { method: 'POST' });
      const data = await res.json();
      if (data.status !== 'ok') {
        body.innerHTML = `<div class="caveat">${data.message || 'Pas encore de réponses.'}</div>`;
        return;
      }
      const cm = data.confusion_matrix_human_rows_ai_cols;
      body.innerHTML = `
        <div class="kpis">
          <div class="kpi"><strong>${(data.exact_agreement_rate * 100).toFixed(1)} %</strong>Accord exact</div>
          <div class="kpi"><strong>${(data.within_one_agreement_rate * 100).toFixed(1)} %</strong>Accord ±1</div>
          <div class="kpi"><strong>${data.cohen_kappa_linear_weighted ?? '—'}</strong>Kappa linéaire</div>
          <div class="kpi"><strong>${data.cohen_kappa_quadratic_weighted ?? '—'}</strong>Kappa quadratique</div>
        </div>
        <div style="font-size:13px; color:var(--muted);">
          Paires validées : ${data.annotated_pairs} / ${data.total_sample_pairs} · MAE : ${data.mean_absolute_error} · Kappa non pondéré : ${data.cohen_kappa_unweighted ?? '—'}
        </div>
        <table>
          <thead><tr><th>Humain \\ IA</th><th>0</th><th>1</th><th>2</th></tr></thead>
          <tbody>
            <tr><td><strong>0</strong></td><td>${cm[0][0]}</td><td>${cm[0][1]}</td><td>${cm[0][2]}</td></tr>
            <tr><td><strong>1</strong></td><td>${cm[1][0]}</td><td>${cm[1][1]}</td><td>${cm[1][2]}</td></tr>
            <tr><td><strong>2</strong></td><td>${cm[2][0]}</td><td>${cm[2][1]}</td><td>${cm[2][2]}</td></tr>
          </tbody>
        </table>
        <div class="caveat"><strong>Limite :</strong> ${data.limitation}<br/><strong>Candidats non annotés :</strong> ${data.unannotated_policy}</div>`;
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

    parser = argparse.ArgumentParser(description="Interface locale en aveugle (audit 15 paires).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8051)
    parser.add_argument(
        "--sample",
        type=Path,
        default=DEFAULT_CONFIG.reports_dir / "human_validation_sample_15.csv",
    )
    args = parser.parse_args()

    app = create_audit_app(sample_csv=args.sample)
    print(f"Interface d'audit en aveugle prête : http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
