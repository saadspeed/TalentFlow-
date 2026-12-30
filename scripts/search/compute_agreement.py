"""Calcule l'accord humain / automatique et le coefficient Kappa de Cohen pondéré
sur l'échantillon d'audit de 15 paires (`reports/search/human_validation_sample_15.csv`).

Ne fabrique aucune annotation humaine.

Usage depuis la racine du projet :
    python -m scripts.search.compute_agreement
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from src.search.config import DEFAULT_CONFIG


def compute_human_ai_agreement(
    sample_csv: Path | None = None,
    *,
    output_json: Path | None = None,
    append_report_md: Path | None = None,
) -> dict[str, Any]:
    csv_path = sample_csv or (DEFAULT_CONFIG.reports_dir / "human_validation_sample_15.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"Échantillon introuvable : {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    ai_labels: list[int] = []
    human_labels: list[int] = []
    per_pair: list[dict[str, Any]] = []

    for r in rows:
        raw_ai = (r.get("ai_relevance") or "").strip()
        raw_h = (r.get("human_relevance") or "").strip()
        src = (r.get("annotation_source") or "").strip()
        if raw_ai in ("0", "1", "2") and raw_h in ("0", "1", "2") and src != "pending_human_audit":
            ai_v = int(raw_ai)
            h_v = int(raw_h)
            ai_labels.append(ai_v)
            human_labels.append(h_v)
            per_pair.append(
                {
                    "query_id": r["query_id"],
                    "candidate_id": r["candidate_id"],
                    "ai_relevance": ai_v,
                    "human_relevance": h_v,
                    "diff": h_v - ai_v,
                    "exact_match": ai_v == h_v,
                }
            )

    n = len(human_labels)
    total = len(rows)
    if n == 0:
        return {
            "status": "no_human_labels",
            "total": total,
            "annotated": 0,
            "message": "Aucune validation humaine renseignée pour le moment.",
        }

    ai_arr = np.asarray(ai_labels, dtype=int)
    h_arr = np.asarray(human_labels, dtype=int)

    exact_acc = float(np.mean(ai_arr == h_arr))
    within_1 = float(np.mean(np.abs(ai_arr - h_arr) <= 1))
    mae = float(np.mean(np.abs(ai_arr - h_arr)))

    # Gestion sûre du cas dégénéré (une seule classe présente)
    unique_all = set(ai_labels) | set(human_labels)
    if len(unique_all) < 2:
        kappa_unweighted = None
        kappa_linear = None
        kappa_quadratic = None
    else:
        kappa_unweighted = round(float(cohen_kappa_score(h_arr, ai_arr, labels=[0, 1, 2])), 4)
        kappa_linear = round(float(cohen_kappa_score(h_arr, ai_arr, labels=[0, 1, 2], weights="linear")), 4)
        kappa_quadratic = round(float(cohen_kappa_score(h_arr, ai_arr, labels=[0, 1, 2], weights="quadratic")), 4)

    cm = confusion_matrix(h_arr, ai_arr, labels=[0, 1, 2]).tolist()

    payload: dict[str, Any] = {
        "status": "ok",
        "sample_csv": str(csv_path),
        "total_sample_pairs": total,
        "annotated_pairs": n,
        "complete": n == total,
        "exact_agreement_rate": round(exact_acc, 4),
        "within_one_agreement_rate": round(within_1, 4),
        "mean_absolute_error": round(mae, 4),
        "cohen_kappa_unweighted": kappa_unweighted,
        "cohen_kappa_linear_weighted": kappa_linear,
        "cohen_kappa_quadratic_weighted": kappa_quadratic,
        "confusion_matrix_human_rows_ai_cols": cm,
        "labels_order": [0, 1, 2],
        "unannotated_policy": (
            "Dans le calcul des métriques IR (Precision@K, Recall@K, MRR, NDCG@10), les candidats "
            "présents dans le Top-K mais absents du pool annoté sont traités de façon conservative "
            "comme non pertinents dans Precision@K et n'entrent pas dans le dénominateur du "
            "pooled Recall@K. Ce comportement peut sous-estimer la précision réelle et faire "
            "apparaître le Recall@5 comme une borne supérieure locale."
        ),
        "limitation": (
            "Audit humain partiel sur un échantillon stratifié de 15 paires (sur 150 paires "
            "du pool et 79 410 paires possibles). Ne constitue pas une évaluation humaine exhaustive."
        ),
        "per_pair": per_pair,
    }

    out_json = output_json or (DEFAULT_CONFIG.reports_dir / "human_ai_agreement.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    payload["output_json"] = str(out_json)

    # Mise à jour additive et idempotente du rapport scientifique
    report_path = append_report_md or (DEFAULT_CONFIG.reports_dir / "ai_assisted_evaluation_report.md")
    if report_path.exists():
        marker = "\n## 7. Audit humain partiel (15 paires — accord humain / IA)\n"
        base_text = report_path.read_text(encoding="utf-8")
        if marker in base_text:
            base_text = base_text.split(marker, 1)[0].rstrip() + "\n"

        section = [
            marker.strip(),
            "",
            f"> **Statut :** audit humain **partiel** ({n} / {total} paires validées). Ne constitue **pas** une évaluation humaine exhaustive.",
            "",
            f"- **Taux d'accord exact humain / IA :** **{exact_acc * 100:.1f} %** (`{int(np.sum(ai_arr == h_arr))} / {n}`)",
            f"- **Accord à ±1 niveau :** **{within_1 * 100:.1f} %**",
            f"- **Erreur absolue moyenne (MAE) :** `{mae:.4f}`",
            f"- **Kappa de Cohen (non pondéré) :** `{kappa_unweighted}`",
            f"- **Kappa de Cohen pondéré (linéaire) :** `{kappa_linear}`",
            f"- **Kappa de Cohen pondéré (quadratique) :** `{kappa_quadratic}`",
            "",
            "### Matrice de confusion (lignes = Humain, colonnes = IA, ordre `[0, 1, 2]`)",
            "",
            "| Humain \\ IA | 0 | 1 | 2 |",
            "|---|---:|---:|---:|",
            f"| **0** | {cm[0][0]} | {cm[0][1]} | {cm[0][2]} |",
            f"| **1** | {cm[1][0]} | {cm[1][1]} | {cm[1][2]} |",
            f"| **2** | {cm[2][0]} | {cm[2][1]} | {cm[2][2]} |",
            "",
            "### Gestion des candidats non annotés et limites du pool incomplet",
            f"- {payload['unannotated_policy']}",
            "",
        ]
        report_path.write_text(base_text + "\n" + "\n".join(section), encoding="utf-8")
        payload["report_md"] = str(report_path)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculer l'accord humain / IA (Kappa de Cohen pondéré).")
    parser.add_argument(
        "--sample",
        type=Path,
        default=DEFAULT_CONFIG.reports_dir / "human_validation_sample_15.csv",
    )
    args = parser.parse_args()
    res = compute_human_ai_agreement(args.sample)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
