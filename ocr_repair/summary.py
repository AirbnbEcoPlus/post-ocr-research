"""Résumés de réglage : run courant et agrégat global.

Les fichiers de résultat par modèle/méthode restent la source de vérité.
Le résumé global est reconstruit à partir d'eux, donc un run qui échoue ne
peut plus effacer les résultats des runs précédents.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .evaluate import METRICS

SUMMARY_FILES = {"global_summary.json", "summary.json", "latest_run.json"}


def selection_slug(selection: dict[str, Any] | None) -> str:
    """Identifiant court et lisible d'un échantillon."""
    if not selection:
        return "all"
    mode = str(selection.get("mode", "all"))
    size = selection.get("size", 0)
    seed = selection.get("seed")
    slug = f"{mode}{size}"
    if seed is not None:
        slug += f"-seed{seed}"
    return slug


def _run_id(payload: dict[str, Any]) -> str:
    existing = payload.get("run_id")
    if existing:
        return str(existing)
    created = str(payload.get("created_at", "inconnu")).replace(":", "").replace("-", "")
    selection = payload.get("selection") or {}
    return f"{created}__{selection_slug(selection)}"


def result_row(payload: dict[str, Any]) -> dict[str, Any]:
    """Aplatit un fichier de résultat en une ligne de résumé."""
    selection = payload.get("selection") or {}
    scores = payload.get("scores") or {}
    averaged = scores.get("averaged_scores") or {}
    documents = len(scores.get("per_document") or [])
    missing = len(scores.get("missing_documents") or [])

    generation = payload.get("generation") or {}
    method = payload.get("method", "")
    generation_key = generation.get("key") or (
        "baseline" if method == "baseline" else "default"
    )
    row: dict[str, Any] = {
        "run_id": _run_id(payload),
        "created_at": payload.get("created_at", ""),
        "status": payload.get("status", ""),
        "dataset": payload.get("dataset", ""),
        "split": payload.get("split", ""),
        "language": payload.get("language", ""),
        "selection_key": selection_slug(selection),
        "selection_mode": selection.get("mode") or "",
        "selection_size": selection.get("size", ""),
        "selection_seed": selection.get("seed") or "",
        "selection_documents": len(selection.get("document_ids") or []),
        "generation_key": generation_key,
        "max_tokens": (
            generation.get("max_tokens")
            if generation.get("max_tokens") is not None
            else ""
        ),
        "no_think": generation.get("no_think", ""),
        "model": payload.get("model", ""),
        "method": method,
        "system": payload.get("system", ""),
        "prompt_version": payload.get("prompt_version", ""),
        "prompt_digest": payload.get("prompt_digest", ""),
        "documents_coupes": len(payload.get("documents_coupes") or []),
        "documents": documents,
        "missing_documents": missing,
        "error": payload.get("error", ""),
    }
    for metric in METRICS:
        value = averaged.get(metric)
        if value is None:
            continue
        row[metric] = value[0]
        row[f"{metric}_lo"] = value[1]
        row[f"{metric}_hi"] = value[2]
    return row


def write_rows(directory: Path, rows: list[dict[str, Any]], stem: str = "summary") -> None:
    """Écrit un JSON et un CSV avec l'union des colonnes."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{stem}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with (directory / f"{stem}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_result_payloads(directory: Path) -> list[dict[str, Any]]:
    """Charge tous les fichiers de résultat d'un dossier de tuning."""
    payloads: list[dict[str, Any]] = []
    for path in sorted(Path(directory).glob("*.json")):
        if path.name in SUMMARY_FILES:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(payload, dict) or "system" not in payload:
            continue
        payloads.append(payload)
    return payloads


def read_global_rows(directory: Path) -> list[dict[str, Any]]:
    directory = Path(directory)
    path = directory / "global_summary.csv"
    if not path.exists():
        rebuild_global(directory)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _deduplicate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Garde la version la plus récente pour un même système et échantillon."""
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = (
            row.get("dataset"),
            row.get("split"),
            row.get("language"),
            row.get("selection_key"),
            row.get("generation_key"),
            row.get("system"),
            row.get("prompt_digest"),
        )
        previous = latest.get(key)
        if previous is None or str(row.get("created_at", "")) >= str(
            previous.get("created_at", "")
        ):
            latest[key] = row
    return sorted(
        latest.values(),
        key=lambda row: (
            str(row.get("selection_key", "")),
            str(row.get("system", "")),
        ),
    )


def rebuild_global(directory: Path, latest_run: str | None = None) -> list[dict[str, Any]]:
    """Reconstruit le résumé global à partir de tous les fichiers de résultat.

    Écrit aussi `latest_run.json`, pointeur utilisé par le notebook et le
    graphe du dernier run.
    """
    directory = Path(directory)
    payloads = read_result_payloads(directory)
    rows = _deduplicate([result_row(payload) for payload in payloads])
    write_rows(directory, rows, stem="global_summary")

    if latest_run is not None:
        selected = [
            payload for payload in payloads if _run_id(payload) == latest_run
        ]
        payload = max(selected, key=lambda item: item.get("created_at", ""), default=None)
    else:
        payload = max(payloads, key=lambda item: item.get("created_at", ""), default=None)

    if payload is not None:
        run_id = _run_id(payload)
        pointer = {
            "run_id": run_id,
            "created_at": payload.get("created_at", ""),
            "selection": payload.get("selection"),
            "summary_json": str(directory / "runs" / run_id / "summary.json"),
            "summary_csv": str(directory / "runs" / run_id / "summary.csv"),
        }
        (directory / "latest_run.json").write_text(
            json.dumps(pointer, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return rows
