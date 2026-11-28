"""Calcul des scores : un seul chemin, celui du scorer officiel.

`Evaluation(...).score_over_datasets(normalize=True)` normalise la référence,
l'hypothèse système et l'hypothèse OCR avec la même fonction, avant de
calculer cMER/wMER. Aucune normalisation maison ne doit être appliquée en
amont : sinon les trois textes ne sont plus traités pareil.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

try:  # installation normale
    from hipe_ocrepair_scorer import (
        Evaluation,
        align_records,
        mer_from_counts,
        norm,
    )
except ModuleNotFoundError:  # dépôt cloné sans `pip install -e`
    _LOCAL_SCORER = Path(__file__).resolve().parents[1] / "HIPE-OCRepair-scorer"
    if _LOCAL_SCORER.is_dir():
        sys.path.insert(0, str(_LOCAL_SCORER))
    from hipe_ocrepair_scorer import (
        Evaluation,
        align_records,
        mer_from_counts,
        norm,
    )

from jiwer import process_characters

from .io import document_id, with_baseline

METRICS = (
    "cmer_micro",
    "cmer_macro",
    "wmer_micro",
    "wmer_macro",
    "pref_score_cmer_macro",
)


def ensure_scorable(reference: list[dict[str, Any]]) -> None:
    """Refuse de scorer un fichier dont le ground truth est masqué."""
    if not reference:
        raise ValueError("fichier de référence vide")
    if all(
        not (record.get("ground_truth") or {}).get("transcription_unit")
        for record in reference
    ):
        raise ValueError(
            "ce fichier n'a pas de ground truth (fichier masked-test ?) : "
            "il ne peut pas être scoré"
        )


def _included(reference: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        record
        for record in reference
        if not (
            (record.get("ground_truth") or {}).get(
                "exclude_from_icdar_evaluation"
            )
            is True
        )
    ]


def _cmer(reference_text: str, hypothesis_text: str) -> float:
    """cMER d'un document, avec la normalisation exacte du scorer."""
    output = process_characters(norm(reference_text), norm(hypothesis_text))
    return float(
        mer_from_counts(
            output.hits,
            output.substitutions,
            output.deletions,
            output.insertions,
        )
    )


def score(
    reference: list[dict[str, Any]],
    hypothesis: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score une hypothèse avec la normalisation officielle.

    Retourne les scores agrégés, les scores par dataset et le cMER par
    document (système et baseline OCR), utile aux notebooks.
    """
    ensure_scorable(reference)
    merged = align_records(reference, hypothesis)
    evaluation = Evaluation(merged)
    results = evaluation.score_over_datasets(normalize=True)

    averaged = {
        name: [float(value) for value in values]
        for name, values in results["averaged_scores"].items()
    }
    folds = {
        fold: {
            name: [float(value) for value in values]
            for name, values in metrics.items()
        }
        for fold, metrics in results["fold_scores"].items()
    }

    cmer_system = evaluation.example_level_measures["cmer"]
    per_document = [
        {
            "document_id": document_id(example),
            "cmer_system": float(cmer_system(example)),
            "cmer_baseline": _cmer(
                example["ground_truth"]["transcription_unit"],
                example["ocr_hypothesis"]["transcription_unit"],
            ),
        }
        for example in evaluation.data
    ]

    included_ids = {document_id(record) for record in _included(reference)}
    hypothesis_ids = {document_id(record) for record in hypothesis}
    missing = sorted(included_ids - hypothesis_ids)

    return {
        "averaged_scores": averaged,
        "fold_scores": folds,
        "per_document": per_document,
        "missing_documents": missing,
    }


def evaluate_all(
    reference: list[dict[str, Any]],
    systems: dict[str, list[dict[str, Any]]],
    *,
    include_baseline: bool = True,
) -> dict[str, dict[str, Any]]:
    """Évalue la baseline OCR et chaque système avec exactement le même chemin."""
    report: dict[str, dict[str, Any]] = {}
    if include_baseline:
        baseline_hypothesis = [with_baseline(record) for record in reference]
        report["baseline-ocr"] = score(reference, baseline_hypothesis)
    for label, hypothesis in systems.items():
        report[label] = score(reference, hypothesis)
    return report


def rows_from_report(
    report: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aplatit un rapport de scores en lignes comparables."""
    rows: list[dict[str, Any]] = []
    for label, result in report.items():
        averaged = result["averaged_scores"]
        row: dict[str, Any] = {
            "system": label,
            "documents": len(result["per_document"]),
            "missing_documents": len(result["missing_documents"]),
        }
        for metric in METRICS:
            value = averaged.get(metric)
            if value is not None:
                row[metric] = value[0]
                row[f"{metric}_lo"] = value[1]
                row[f"{metric}_hi"] = value[2]
        rows.append(row)
    return rows


def _format_ci(row: dict[str, Any], metric: str) -> str:
    value = row.get(metric)
    if value is None:
        return "—"
    low = row.get(f"{metric}_lo")
    high = row.get(f"{metric}_hi")
    if low is None or high is None:
        return f"{value:.4f}"
    return f"{value:.4f} [{low:.4f}, {high:.4f}]"


def format_table(rows: list[dict[str, Any]]) -> str:
    """Tableau texte, sans dépendance à pandas."""
    if not rows:
        return "aucun système à afficher"
    headers = ["système", "cMER micro", "cMER macro", "wMER micro"]
    body = []
    for row in rows:
        body.append(
            [
                str(row["system"]),
                _format_ci(row, "cmer_micro"),
                _format_ci(row, "cmer_macro"),
                _format_ci(row, "wmer_micro"),
            ]
        )
    widths = [
        max(len(headers[index]), *(len(line[index]) for line in body))
        for index in range(len(headers))
    ]
    lines = [
        "  ".join(
            header.ljust(width) for header, width in zip(headers, widths)
        ),
        "  ".join("-" * width for width in widths),
    ]
    for line in body:
        lines.append(
            "  ".join(value.ljust(width) for value, width in zip(line, widths))
        )
    return "\n".join(lines)
