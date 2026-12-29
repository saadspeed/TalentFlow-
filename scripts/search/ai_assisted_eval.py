"""Évaluation semi-automatique 100 % locale (AI-assisted) pour le Module 2.

Principes d'intégrité scientifique :
- 100 % local (aucune donnée CV envoyée vers une API externe).
- Indépendant des scores de ranking BM25/E5/Hybride (évite le biais circulaire).
- Préserve intégralement les annotations humaines existantes (`human_*`).
- Marque explicitement les labels générés comme `ai_assisted_rule_based`
  (JAMAIS comme `human_*`).
- Produit un échantillon stratifié de 15 paires pour audit humain rapide.
- Documente explicitement les biais de l'évaluation assistée par IA et les
  limites du `pooled Recall@5`.

Usage depuis la racine du projet :
    python -m scripts.search.ai_assisted_eval
"""

from __future__ import annotations

import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.search.config import DEFAULT_CONFIG
from src.search.data_loader import load_candidates_from_csv
from src.search.evaluation import evaluate_ranked_results
from src.search.search_service import get_search_service
from src.search.text_processing import extract_known_skills, normalize_text, tokenize_cv

# Concepts bilingues FR/EN vérifiables directement dans le texte des CV (par query_id)
QUERY_CONCEPTS: dict[str, tuple[str, ...]] = {
    "Q01": ("python", "sql", "backend", "api", "django", "flask", "fastapi", "database", "postgresql", "mysql", "server"),
    "Q02": ("data scientist", "data science", "machine learning", "nlp", "natural language", "scikit-learn", "tensorflow", "pytorch", "python", "deep learning"),
    "Q03": ("human resources", "hr", "recruitment", "recruiting", "hiring", "interview", "onboarding", "talent", "staffing", "employee"),
    "Q04": ("financial analyst", "finance", "budget", "forecast", "gaap", "accounting", "variance", "financial"),
    "Q05": ("java", "spring", "spring boot", "microservice", "rest api", "restful", "backend", "j2ee", "hibernate"),
    "Q06": ("devops", "docker", "aws", "kubernetes", "ci/cd", "jenkins", "terraform", "linux", "cloud", "ansible"),
    "Q07": ("nurse", "nursing", "patient", "care", "emergency", "hospital", "clinical", "registered nurse", "healthcare"),
    "Q08": ("sales", "b2b", "negotiation", "account", "client", "business development", "revenue", "pipeline", "closing"),
    "Q09": ("sql server", "etl", "power bi", "reporting", "business intelligence", "bi", "ssrs", "ssis", "data warehouse", "sql"),
    "Q10": ("civil engineer", "civil", "construction", "autocad", "project management", "structural", "site", "engineering"),
    "Q11": ("react", "node.js", "nodejs", "typescript", "javascript", "full stack", "fullstack", "web", "frontend", "backend"),
    "Q12": ("c++", "linux", "embedded", "software engineer", "firmware", "microcontroller", "rtos", "c "),
    "Q13": (".net", "dotnet", "c#", "asp.net", "mvc", "sql", "visual studio", "entity framework"),
    "Q14": ("security", "cybersecurity", "network", "firewall", "siem", "ids", "ips", "penetration", "vulnerability", "cisco"),
    "Q15": ("talent acquisition", "recruiter", "recruitment", "onboarding", "hris", "payroll", "sourcing", "hr"),
    "Q16": ("accountant", "accounting", "audit", "tax", "financial statement", "balance sheet", "gaap", "cpa", "ledger"),
    "Q17": ("digital marketing", "seo", "sem", "social media", "campaign", "google analytics", "ppc", "content marketing", "marketing"),
    "Q18": ("project manager", "agile", "scrum", "kanban", "jira", "digital transformation", "stakeholder", "sprint", "pmo"),
    "Q19": ("spark", "hadoop", "big data", "scala", "hive", "etl", "data pipeline", "kafka", "mapreduce"),
    "Q20": ("lawyer", "attorney", "advocate", "legal", "contract", "compliance", "litigation", "law", "counsel"),
    "Q21": ("qa", "automation", "selenium", "test plan", "regression", "testing", "webdriver", "testng", "junit"),
    "Q22": ("ux", "ui", "figma", "wireframe", "prototype", "user experience", "user interface", "web design", "designer"),
    "Q23": ("mechanical engineer", "mechanical", "cad", "solidworks", "manufacturing", "quality", "autocad", "design"),
    "Q24": ("teacher", "teaching", "education", "curriculum", "classroom", "training", "instructor", "pedagogy", "student"),
    "Q25": ("chef", "culinary", "menu", "kitchen", "cooking", "food", "restaurant", "catering", "hospitality"),
    "Q26": ("cloud", "architecture", "microservice", "terraform", "aws", "azure", "gcp", "docker", "kubernetes", "devops"),
    "Q27": ("salesforce", "crm", "apex", "visualforce", "automation", "administrator", "workflow", "sales cloud"),
    "Q28": ("public relations", "pr", "press", "media", "communication", "campaign", "journalist", "brand"),
    "Q29": ("blockchain", "smart contract", "solidity", "ethereum", "distributed ledger", "web3", "cryptography", "hyperledger"),
    "Q30": ("excel", "dashboard", "kpi", "data analysis", "analyst", "reporting", "pivot", "sql", "tableau", "power bi"),
}

FIELDNAMES = [
    "query_id",
    "query",
    "candidate_id",
    "relevance",
    "justification",
    "annotation_source",
]


def _score_pair_evidence(
    query_id: str,
    query_text: str,
    expected_categories: set[str],
    candidate_category: str | None,
    resume_text: str,
) -> tuple[int, str, dict[str, Any]]:
    """Évalue une paire `(requête, CV)` à partir des preuves réelles du CV (0 / 1 / 2)."""
    norm_text = normalize_text(resume_text)
    cat_match = (candidate_category or "") in expected_categories

    # Preuves conceptuelles bilingues FR/EN dans le texte réel du CV
    concepts = QUERY_CONCEPTS.get(query_id, ())
    matched_concepts: list[str] = []
    for concept in concepts:
        c_norm = normalize_text(concept)
        if c_norm and c_norm in norm_text:
            matched_concepts.append(concept.strip())
    matched_concepts = list(dict.fromkeys(matched_concepts))

    # Preuves de compétences techniques exactes
    q_skills = set(extract_known_skills(query_text))
    c_skills = set(extract_known_skills(resume_text))
    matched_skills = sorted(q_skills & c_skills)

    # Termes directs de la requête retrouvés dans le CV
    q_tokens = [t for t in tokenize_cv(query_text, include_phrases=False, drop_query_stopwords=True) if len(t) >= 3]
    doc_tokens = set(tokenize_cv(resume_text, include_phrases=False, drop_query_stopwords=False))
    matched_tokens = list(dict.fromkeys(t for t in q_tokens if t in doc_tokens))

    n_evidence = len(set(matched_concepts) | {s.lower() for s in matched_skills})
    top_ev = matched_concepts[:5] if matched_concepts else matched_tokens[:5]
    ev_str = ", ".join(top_ev) if top_ev else "aucun terme clé direct"
    cat_label = candidate_category or "UNKNOWN"

    if cat_match and n_evidence >= 2:
        score = 2
        justif = f"[AI-assisted] Catégorie alignée ({cat_label}) ; preuves CV : {ev_str}."
    elif cat_match and n_evidence >= 1:
        score = 1
        justif = f"[AI-assisted] Catégorie alignée ({cat_label}) mais preuves partielles : {ev_str}."
    elif (not cat_match) and n_evidence >= 3:
        score = 1
        justif = f"[AI-assisted] Catégorie différente ({cat_label}) mais compétences transverses présentes : {ev_str}."
    elif (not cat_match) and len(matched_skills) >= 2:
        score = 1
        justif = f"[AI-assisted] Catégorie différente ({cat_label}) mais compétences requises présentes : {', '.join(matched_skills[:4])}."
    else:
        score = 0
        if cat_match:
            justif = f"[AI-assisted] Catégorie proche ({cat_label}) mais preuves insuffisantes dans le CV."
        else:
            justif = f"[AI-assisted] Catégorie incompatible ({cat_label}) ; preuves limitées ({ev_str})."

    meta = {
        "cat_match": cat_match,
        "matched_concepts": matched_concepts,
        "matched_skills": matched_skills,
        "n_evidence": n_evidence,
    }
    return score, justif, meta


def _generate_charts(
    results: list[dict[str, Any]],
    label_dist: dict[str, int],
    out_dir: Path,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    labels = [r["method"] for r in results]
    x = np.arange(len(labels))
    w = 0.2

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(x - 1.5 * w, [r["recall_at_5"] for r in results], w, label="Recall@5 (pool)", color="#2563eb")
    ax.bar(x - 0.5 * w, [r["precision_at_5"] for r in results], w, label="Precision@5", color="#0ea5e9")
    ax.bar(x + 0.5 * w, [r["mrr"] for r in results], w, label="MRR", color="#10b981")
    ax.bar(x + 1.5 * w, [r["ndcg_at_10"] for r in results], w, label="NDCG@10", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Évaluation semi-automatique (AI-assisted, non validée humainement)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    p1 = out_dir / "ai_assisted_methods_comparison.png"
    plt.savefig(p1, dpi=150)
    plt.close(fig)
    generated.append(str(p1))

    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    ax.bar(x - 0.18, [r["latency"]["mean_ms"] for r in results], 0.35, label="Moyenne (ms)", color="#6366f1")
    ax.bar(x + 0.18, [r["latency"]["p95_ms"] for r in results], 0.35, label="P95 (ms)", color="#ef4444")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylabel("Latence (ms)")
    ax.set_title("Latence par requête — Évaluation semi-automatique (30 requêtes)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    p2 = out_dir / "ai_assisted_latency_comparison.png"
    plt.savefig(p2, dpi=150)
    plt.close(fig)
    generated.append(str(p2))

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    cats = ["0 (Non pertinent)", "1 (Partiel)", "2 (Très pertinent)"]
    vals = [label_dist.get("0", 0), label_dist.get("1", 0), label_dist.get("2", 0)]
    bars = ax.bar(cats, vals, color=["#ef4444", "#f59e0b", "#10b981"])
    ax.set_ylabel("Nombre de paires")
    ax.set_title("Distribution des notes (148 AI-assisted + 2 humaines)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1, str(v), ha="center", va="bottom", fontweight="bold")
    plt.tight_layout()
    p3 = out_dir / "ai_assisted_label_distribution.png"
    plt.savefig(p3, dpi=150)
    plt.close(fig)
    generated.append(str(p3))

    return generated


def run_ai_assisted_evaluation(
    *,
    input_csv: Path | None = None,
    output_csv: Path | None = None,
    sample_csv: Path | None = None,
    alpha: float = 0.85,
    seed: int = 42,
) -> dict[str, Any]:
    reports_dir = DEFAULT_CONFIG.reports_dir
    in_csv = input_csv or (reports_dir / "annotations_human.csv")
    backup_csv = reports_dir / "annotations_human_backup.csv"
    out_csv = output_csv or (reports_dir / "annotations_semi_auto.csv")
    out_sample = sample_csv or (reports_dir / "human_validation_sample_15.csv")

    if not in_csv.exists():
        raise FileNotFoundError(f"Pool introuvable : {in_csv}")

    # Sauvegarde de sécurité du fichier humain d'origine (ne jamais l'écraser)
    if not backup_csv.exists():
        shutil.copy2(in_csv, backup_csv)

    queries_meta = {
        q["query_id"]: q
        for q in json.loads(
            (DEFAULT_CONFIG.project_root / "docs" / "search" / "benchmark_queries.json").read_text(encoding="utf-8")
        )
    }
    candidates = load_candidates_from_csv(DEFAULT_CONFIG.resumes_csv_path)
    cand_by_id = {c.candidate_id: c for c in candidates}

    with in_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    preserved_human = 0
    ai_annotated = 0
    final_rows: list[dict[str, str]] = []
    source_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    by_label_ai: dict[int, list[dict[str, str]]] = defaultdict(list)

    for row in rows:
        src = (row.get("annotation_source") or "").strip()
        rel = (row.get("relevance") or "").strip()

        # Préserver strictement toute annotation humaine existante
        if src and src != "pending_human_annotation" and not src.startswith("ai_assisted") and rel in ("0", "1", "2"):
            preserved_human += 1
            source_counts[src] += 1
            label_counts[rel] += 1
            final_rows.append(dict(row))
            continue

        qid = row["query_id"]
        qmeta = queries_meta.get(qid, {})
        exp_cats = set(qmeta.get("expected_categories", []))
        cand = cand_by_id.get(row["candidate_id"])
        cand_cat = cand.category if cand else "UNKNOWN"
        resume_text = cand.resume_text if cand else ""

        score, justif, _ = _score_pair_evidence(
            qid,
            row["query"],
            exp_cats,
            cand_cat,
            resume_text,
        )
        new_row = {
            "query_id": qid,
            "query": row["query"],
            "candidate_id": row["candidate_id"],
            "relevance": str(score),
            "justification": justif,
            "annotation_source": "ai_assisted_rule_based",
        }
        ai_annotated += 1
        source_counts["ai_assisted_rule_based"] += 1
        label_counts[str(score)] += 1
        by_label_ai[score].append({**new_row, "category": cand_cat, "language": qmeta.get("language", "?")})
        final_rows.append(new_row)

    # Écriture du fichier semi-automatique séparé (l'original annotations_human.csv reste intact)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(final_rows)

    # Sélection stratifiée d'un échantillon représentatif de 15 paires (5 par note 0/1/2)
    rng = random.Random(seed)
    sample_rows: list[dict[str, str]] = []
    used_qids: set[str] = set()
    for lbl in (2, 1, 0):
        pool = list(by_label_ai[lbl])
        rng.shuffle(pool)
        picked = 0
        # Privilégier des requêtes distinctes
        for item in pool:
            if item["query_id"] not in used_qids:
                used_qids.add(item["query_id"])
                sample_rows.append(item)
                picked += 1
                if picked >= 5:
                    break
        if picked < 5:
            for item in pool:
                if item not in sample_rows:
                    sample_rows.append(item)
                    picked += 1
                    if picked >= 5:
                        break

    sample_fields = [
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
    with out_sample.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sample_fields)
        writer.writeheader()
        for item in sample_rows:
            writer.writerow(
                {
                    "query_id": item["query_id"],
                    "language": item["language"],
                    "query": item["query"],
                    "candidate_id": item["candidate_id"],
                    "category": item["category"],
                    "ai_relevance": item["relevance"],
                    "ai_justification": item["justification"],
                    "human_relevance": "",  # À remplir par Bilal pour audit
                    "human_justification": "",
                    "annotation_source": "pending_human_audit",
                }
            )

    # Calcul des métriques comparatives sur les 150 paires (étiquetées ai_assisted_pooled)
    rel_by_qid: dict[str, dict[str, float]] = defaultdict(dict)
    qtext_by_qid: dict[str, str] = {}
    for row in final_rows:
        qtext_by_qid[row["query_id"]] = row["query"]
        rel_by_qid[row["query_id"]][row["candidate_id"]] = float(row["relevance"])

    eval_qids = [qid for qid, rm in rel_by_qid.items() if any(v > 0 for v in rm.values())]

    service = get_search_service()
    service.embedding_engine.local_files_only = True

    modes = [
        ("BM25Okapi", "bm25", "weighted", 0.0),
        ("E5 + FAISS", "semantic", "weighted", 1.0),
        (f"Hybride pondéré (α={alpha})", "hybrid", "weighted", alpha),
        (f"Hybride RRF (α={alpha})", "hybrid", "rrf", alpha),
    ]

    results: list[dict[str, Any]] = []
    coverage: dict[str, list[int]] = defaultdict(list)
    for label, mode, fusion_method, a in modes:
        ranked_lists = []
        rel_lists = []
        latencies = []
        for qid in eval_qids:
            resp = service.search_detailed(
                qtext_by_qid[qid],
                top_k=10,
                mode=mode,  # type: ignore[arg-type]
                fusion_method=fusion_method,  # type: ignore[arg-type]
                alpha=a,
            )
            ranked = [r.candidate_id for r in resp.results]
            ranked_lists.append(ranked)
            rel_lists.append(rel_by_qid[qid])
            latencies.append(resp.latency_ms)
            coverage[label].append(len(set(ranked[:5]) & set(rel_by_qid[qid].keys())))

        summary = evaluate_ranked_results(
            ranked_lists,
            rel_lists,
            method=label,
            split="semi_auto_all_30",
            evaluation_type="ai_assisted_pooled",
            latencies_ms=latencies,
        )
        results.append(summary.to_dict())

    plots = _generate_charts(results, dict(label_counts), reports_dir)

    payload = {
        "evaluation_type": "ai_assisted_pooled",
        "warning": (
            "Évaluation semi-automatique assistée par règles locales (AI-assisted). "
            "NE CONSTITUE PAS une évaluation humaine définitive."
        ),
        "total_pairs": len(final_rows),
        "preserved_human_annotations": preserved_human,
        "ai_assisted_annotations": ai_annotated,
        "source_distribution": dict(source_counts),
        "label_distribution": dict(sorted(label_counts.items())),
        "queries_evaluated": len(eval_qids),
        "queries_without_positive": len(rel_by_qid) - len(eval_qids),
        "mean_top5_pool_coverage": {k: round(float(np.mean(v)), 2) for k, v in coverage.items()},
        "results": results,
        "files": {
            "human_backup": str(backup_csv),
            "semi_auto_csv": str(out_csv),
            "human_validation_sample_15": str(out_sample),
            "plots": plots,
        },
    }

    summary_json = reports_dir / "ai_assisted_evaluation_summary.json"
    summary_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    report_md = reports_dir / "ai_assisted_evaluation_report.md"
    lines = [
        "# Rapport d'évaluation semi-automatique (AI-assisted) — Module 2",
        "",
        "> **AVERTISSEMENT SCIENTIFIQUE :** ces résultats reposent sur **148 annotations automatiques locales** (`ai_assisted_rule_based`) et **2 annotations humaines préservées** (`human_bilal`). Ils ne doivent **pas** être présentés comme une évaluation humaine définitive.",
        "",
        "## 1. Synthèse du jeu annoté",
        f"- **Total de paires :** `{len(final_rows)}` (`30` requêtes × `5` candidats issus d'un pool équitable BM25 / E5 / Hybride)",
        f"- **Annotations humaines préservées (`human_bilal`) :** `{preserved_human}`",
        f"- **Annotations assistées par IA (`ai_assisted_rule_based`) :** `{ai_annotated}`",
        f"- **Distribution des notes :** `0` = **{label_counts.get('0', 0)}**, `1` = **{label_counts.get('1', 0)}**, `2` = **{label_counts.get('2', 0)}**",
        f"- **Requêtes évaluées (≥ 1 pertinent) :** `{len(eval_qids)} / 30`",
        "",
        "## 2. Résultats comparatifs (`ai_assisted_pooled` — NON validés humainement)",
        "",
        "| Méthode | Recall@5 (pool) | Recall@10 (pool) | Precision@5 | Precision@10 | MRR | NDCG@10 | Latence moy (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| **{r['method']}** | {r['recall_at_5']:.4f} | {r['recall_at_10']:.4f} | "
            f"{r['precision_at_5']:.4f} | {r['precision_at_10']:.4f} | {r['mrr']:.4f} | "
            f"{r['ndcg_at_10']:.4f} | {r['latency']['mean_ms']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## 3. Biais potentiels de l'évaluation assistée par IA",
            "1. **Biais lexical** : le juge automatique s'appuie sur des concepts FR/EN et la catégorie ; il peut sous-noter un CV pertinent utilisant des synonymes rares non listés.",
            "2. **Biais de catégorie** : certains profils transverses (ex. Data Analyst classé `FINANCE` ou Python Engineer classé `ENGINEERING`) peuvent être pénalisés ou sur-récompensés selon la catégorie déclarée.",
            "3. **Absence de compréhension fine de la séniorité** : les règles ne distinguent pas toujours finement un profil junior d'un profil senior lorsque les mots-clés techniques sont similaires.",
            "4. **Non-circularité** : l'évaluateur n'utilise aucun score BM25, E5 ou Hybride pour attribuer `0 / 1 / 2`.",
            "",
            "## 4. Limites du `pooled Recall@5`",
            "- Le pool annoté couvre **5 candidats par requête** (`150` paires sur `79 410` possibles).",
            "- Le `Recall@5` affiché est donc un **Recall@5 relatif au pool annoté** (borne supérieure locale) et non un Recall@5 exhaustif sur les 2 647 CV.",
            "- Les candidats présents dans le Top-5 d'un moteur mais absents du pool de 5 candidats sont traités de façon conservative comme non pertinents dans `Precision@5`.",
            "",
            "## 5. Audit humain recommandé (15 paires)",
            f"- Échantillon stratifié généré : `{out_sample}` (`5 × 0`, `5 × 1`, `5 × 2`, requêtes distinctes).",
            "- Renseigner `human_relevance` (`0 / 1 / 2`) pour mesurer le taux d'accord humain / IA avant la soutenance.",
            "",
            "## 6. Graphiques générés localement",
        ]
    )
    for p in plots:
        lines.append(f"- `{p}`")

    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload["files"]["summary_json"] = str(summary_json)
    payload["files"]["report_md"] = str(report_md)
    return payload


def main() -> None:
    res = run_ai_assisted_evaluation()
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
