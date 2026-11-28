"""Graphiques de comparaison des scores (matplotlib)."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .summary import rebuild_global


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _completed(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("cmer_micro") not in (None, "", "None")
        and not row.get("error")
    ]


def _float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return default


def system_label(row: dict[str, Any]) -> str:
    """Étiquette lisible : modèle (avec sa taille), approche, version de prompt.

    Le préfixe fournisseur (`ollama/`, `openrouter/<vendor>/`) et le suffixe de
    backend (`-mlx`) sont retirés, donc deux lignes ne diffèrent que par le
    modèle, l'approche et la version.
    """
    model = str(row.get("model", "")).split("/")[-1] or str(row.get("system", ""))
    model = model.removesuffix("-mlx")
    method = str(row.get("method", ""))
    if method == "baseline":
        return "baseline OCR"
    version = str(row.get("prompt_version", ""))
    label = f"{model} · {method}"
    return f"{label} · {version}" if version else label


def _unique_by_label(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Garde la ligne la plus récente par étiquette affichée.

    Sans le préfixe fournisseur ni le suffixe de génération, deux runs du même
    modèle/approche/version portent la même étiquette : on garde le dernier.
    """
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("selection_key", "")), system_label(row))
        previous = latest.get(key)
        if previous is None or str(row.get("created_at", "")) >= str(
            previous.get("created_at", "")
        ):
            latest[key] = row
    return list(latest.values())


def _annotate(ax: Any, bars: Any, rows: list[dict[str, Any]]) -> None:
    for bar, row in zip(bars, rows):
        value = _float(row, "cmer_micro")
        ax.text(
            bar.get_width() + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.4f}",
            va="center",
            fontsize=8,
        )


def _panel(ax: Any, rows: list[dict[str, Any]], title: str) -> None:
    rows = sorted(rows, key=lambda row: _float(row, "cmer_micro"))
    labels = [system_label(row) for row in rows]
    values = [_float(row, "cmer_micro") for row in rows]
    lows = [_float(row, "cmer_micro_lo", value) for row, value in zip(rows, values)]
    highs = [_float(row, "cmer_micro_hi", value) for row, value in zip(rows, values)]
    errors = [
        [max(0.0, value - low) for value, low in zip(values, lows)],
        [max(0.0, high - value) for value, high in zip(values, highs)],
    ]
    colors = [
        "#9aa0a6" if row.get("method") == "baseline" else "#4c78a8"
        for row in rows
    ]

    bars = ax.barh(
        range(len(rows)),
        values,
        xerr=errors,
        color=colors,
        capsize=3,
        error_kw={"elinewidth": 1, "ecolor": "#555555"},
    )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("cMER micro (plus bas = mieux)")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    baseline = next(
        (value for row, value in zip(rows, values) if row.get("method") == "baseline"),
        None,
    )
    if baseline is not None:
        ax.axvline(
            baseline,
            color="#9aa0a6",
            linestyle="--",
            linewidth=1,
            label="baseline OCR",
        )
        ax.legend(loc="lower right", fontsize=8)

    highest = max(highs) if highs else 0.0
    ax.set_xlim(0, max(0.05, highest * 1.25))
    _annotate(ax, bars, rows)


def _save(fig: Any, output: Path | None) -> Path | None:
    if output is None:
        return None
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    return output


def plot_latest(
    results_dir: Path,
    output: Path | None = None,
) -> Any:
    """Graphe du dernier run de réglage."""
    import matplotlib.pyplot as plt

    results_dir = Path(results_dir)
    pointer_path = results_dir / "latest_run.json"
    if not pointer_path.exists():
        rebuild_global(results_dir)
    if not pointer_path.exists():
        raise ValueError("aucun run de réglage enregistré")

    import json

    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    run_id = pointer.get("run_id", "")
    rows = _read_rows(results_dir / "runs" / run_id / "summary.csv")
    if not rows:
        rows = [
            row
            for row in _read_rows(results_dir / "global_summary.csv")
            if row.get("run_id") == run_id
        ]
    rows = _completed(rows)
    if not rows:
        raise ValueError(f"aucun résultat exploitable pour le run {run_id}")
    selection = pointer.get("selection") or {}
    sample = selection.get("mode", "?")
    size = selection.get("size", len(rows))
    title = f"Dernier run — {run_id}"
    if sample != "?":
        title += f" — {sample} {size} document(s)"

    height = max(3.2, 0.55 * len(rows) + 1.8)
    fig, ax = plt.subplots(figsize=(11, height), constrained_layout=True)
    _panel(ax, rows, title)
    _save(fig, output)
    return fig


def plot_global(
    results_dir: Path,
    output: Path | None = None,
) -> Any:
    """Graphe global, un panneau par échantillon (jamais de mélange de seeds)."""
    import matplotlib.pyplot as plt

    results_dir = Path(results_dir)
    rebuild_global(results_dir)
    rows = _completed(_read_rows(results_dir / "global_summary.csv"))
    rows = _unique_by_label(rows)
    if not rows:
        raise ValueError("aucun résultat de réglage exploitable")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("selection_key", "?"))].append(row)

    ordered = sorted(groups)
    heights = []
    for key in ordered:
        n = len(groups[key])
        heights.append(max(3.2, 0.55 * n + 1.8))

    fig, axes = plt.subplots(
        len(ordered),
        1,
        figsize=(11, sum(heights)),
        constrained_layout=True,
        squeeze=False,
    )
    for ax, key in zip(axes[:, 0], ordered):
        group = groups[key]
        size = group[0].get("selection_size", len(group))
        seed = group[0].get("selection_seed", "")
        title = f"Sélection {key} — {size} document(s)"
        if seed:
            title += f", seed {seed}"
        _panel(ax, group, title)

    _save(fig, output)
    return fig
