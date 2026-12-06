"""Orchestration des figures de comparaison des approches.

Une seule entrée (`plot_approaches`) qui produit les sept figures et un
manifeste `index.json`, pour que le CLI et le notebook partagent exactement le
même rendu.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .approaches import approach_report, format_inventory
from .io import PROJECT_ROOT

DEFAULT_VERSIONS = ("v1", "v2", "v3", "v4")


def plot_approaches(
    results_dir: Path,
    *,
    model: str,
    selection: str | None = None,
    runs_dir: Path | None = None,
    output_dir: Path | None = None,
    versions: tuple[str, ...] = DEFAULT_VERSIONS,
) -> dict[str, Any]:
    """Écrit les figures disponibles et renvoie un index.

    Une figure dont les données manquent est sautée (et signalée dans l'index)
    au lieu de faire échouer tout le run : c'est le cas normal tant que les
    versions v2/v3/v4 n'ont pas été mesurées.
    """
    from . import plots

    results_dir = Path(results_dir)
    runs_dir = Path(runs_dir or PROJECT_ROOT / "runs" / "tuning")
    output_dir = Path(output_dir or PROJECT_ROOT / "results" / "plots" / "approaches")
    output_dir.mkdir(parents=True, exist_ok=True)

    report = approach_report(
        results_dir,
        model=model,
        selection=selection,
        versions=versions,
    )
    rows = report["rows"]
    baseline = report["baseline"]
    selection_key = report["selection"] or "all"
    prefix = f"{report['model_short']}__{selection_key}"

    figures: list[dict[str, Any]] = []

    def attempt(name: str, function: Any, **kwargs: Any) -> None:
        path = output_dir / f"{prefix}__{name}.png"
        try:
            function(**kwargs, output=path)
        except ValueError as error:
            figures.append({"name": name, "path": None, "skipped": str(error)})
            return
        figures.append({"name": name, "path": str(path), "skipped": None})

    attempt(
        "01_approches",
        plots.plot_approach_bars,
        rows=rows,
        model=model,
        baseline=baseline,
        versions=report["version_order"],
    )
    attempt(
        "02_progression",
        plots.plot_approach_deltas,
        rows=rows,
        model=model,
    )
    attempt(
        "03_documents",
        plots.plot_approach_documents,
        rows=rows,
        model=model,
    )
    attempt(
        "04_apparie",
        plots.plot_approach_paired,
        rows=rows,
        model=model,
        method="approche-b",
    )
    attempt(
        "05_metriques",
        plots.plot_approach_metrics,
        rows=rows,
        model=model,
        baseline=baseline,
    )
    attempt(
        "06_chaine",
        plots.plot_approach_pipeline,
        rows=rows,
        model=model,
        runs_dir=runs_dir,
    )
    attempt(
        "07_refus",
        plots.plot_approach_refusals,
        rows=rows,
        model=model,
        runs_dir=runs_dir,
    )
    attempt(
        "08_couverture",
        plots.plot_approach_matrix,
        inventory=report["inventory"],
        model=model,
    )

    index = {
        "model": model,
        "model_short": report["model_short"],
        "selection": selection_key,
        "versions": list(versions),
        "baseline_cmer_micro": (baseline or {}).get("cmer_micro"),
        "inventory": report["inventory"],
        "figures": figures,
    }
    (output_dir / f"{prefix}__index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return index


def format_index(index: dict[str, Any]) -> str:
    """Résumé texte de ce qui a été produit, pour le CLI."""
    lines = [
        f"{index['model']} — sélection {index['selection']}",
        format_inventory(index["inventory"]),
        "",
    ]
    for figure in index["figures"]:
        if figure["path"]:
            lines.append(f"  {Path(figure['path']).name}")
        else:
            lines.append(f"  {figure['name']} : sauté ({figure['skipped'][:80]})")
    return "\n".join(lines)
