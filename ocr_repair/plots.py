"""Graphiques de comparaison des scores (matplotlib)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .approaches import (
    BASELINE_COLOR,
    METRIC_TITLES,
    METRICS,
    metric_value,
    model_name,
    version_color,
)
from .io import PROJECT_ROOT, slugify_model
from .summary import rebuild_global, selection_slug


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


# ---------------------------------------------------------------------------
# Comparaison des approches et des versions de prompts
#
# Ces figures partent de `ocr_repair.approaches` : aucun score n'est recalculé,
# et l'étiquette du modèle est toujours son nom court (`qwen3.5-9b`), jamais
# l'identifiant avec préfixe de provider.
# ---------------------------------------------------------------------------


def _approach_imports() -> Any:
    import matplotlib.pyplot as plt

    return plt


def _require_rows(rows: list[dict[str, Any]], what: str) -> None:
    if not rows:
        raise ValueError(
            f"aucun résultat pour {what}. Lance d'abord un `tune` sur `train`, "
            "ou un `predict --final` puis `score --final` sur `test`."
        )


def _ok_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("ok")]


def _label(row: dict[str, Any]) -> str:
    version = row.get("prompt_version") or "—"
    return f"{row['method']} · {version}"


def _grouped_bars(
    rows: list[dict[str, Any]],
    *,
    metric: str,
    baseline: dict[str, Any] | None,
    versions: list[str],
    lower_is_better: bool = True,
) -> tuple[Any, Any]:
    """Barres groupées approche × version, IC et ligne de baseline."""
    plt = _approach_imports()

    methods = sorted({row["method"] for row in rows}, key=lambda m: (m != "approche-a", m))
    cells = {(row["method"], row["prompt_version"]): row for row in rows}
    width = 0.8 / max(1, len(versions))
    positions = list(range(len(methods)))

    fig, ax = plt.subplots(figsize=(9, max(3.4, 0.9 * len(methods) + 2.2)), constrained_layout=True)
    for index, version in enumerate(versions):
        values: list[float] = []
        errors: list[list[float]] = [[], []]
        labels: list[str] = []
        for position, method in enumerate(methods):
            row = cells.get((method, version))
            value = metric_value(row or {}, metric)
            values.append(0.0 if value is None else value)
            low = metric_value(row or {}, f"{metric}_lo")
            high = metric_value(row or {}, f"{metric}_hi")
            errors[0].append(0.0 if value is None or low is None else max(0.0, value - low))
            errors[1].append(0.0 if value is None or high is None else max(0.0, high - value))
            labels.append(
                "non mesuré"
                if row is None or not row.get("ok")
                else (row.get("error", "")[:18] if row.get("error") else f"{value:.4f}")
            )
        offset = (index - (len(versions) - 1) / 2) * width
        bars = ax.bar(
            [position + offset for position in positions],
            values,
            width=width,
            label=f"prompt {version}",
            color=version_color(version, versions),
            yerr=errors,
            capsize=3,
            error_kw={"elinewidth": 1, "ecolor": "#555555"},
        )
        tops = [
            value + (high if high is not None else 0.0)
            for value, high in zip(values, errors[1])
        ]
        ax.set_ylim(0.0, max(tops + [metric_value(baseline or {}, metric) or 0.0]) * 1.18 or 1.0)
        pad = ax.get_ylim()[1] * 0.015
        for bar, text, value, top in zip(bars, labels, values, tops):
            if value <= 0:
                # version non mesurée : centrée dans le vide, jamais au-dessus
                # du cadre (un axe qui part de 0 laisserait l'étiquette filer)
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    ax.get_ylim()[1] * 0.5,
                    text,
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#777777",
                )
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                top + pad,
                text,
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=0,
            )

    baseline_value = metric_value(baseline or {}, metric)
    if baseline_value is not None:
        ax.axhline(
            baseline_value,
            color=BASELINE_COLOR,
            linestyle="--",
            linewidth=1,
            label="baseline OCR",
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(methods, fontsize=9)
    ax.set_ylabel(METRIC_TITLES.get(metric, metric))
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8)
    # Les barres partent de zéro : on ne peut pas inverser l'axe, sinon elles
    # pendent depuis le haut. « Plus bas = mieux » est dit dans le titre.
    if lower_is_better:
        ax.set_ylim(bottom=0.0)
    return fig, ax


def plot_approach_bars(
    rows: list[dict[str, Any]],
    *,
    model: str,
    baseline: dict[str, Any] | None = None,
    metric: str = "cmer_micro",
    versions: Iterable[str] | None = None,
    output: Path | None = None,
) -> Any:
    """Figure 1 : cMER par approche et par version, avec IC."""
    rows = _ok_rows(rows)
    _require_rows(rows, f"{model_name(model)}")
    versions = list(versions or sorted({row["prompt_version"] for row in rows}))
    fig, ax = _grouped_bars(
        rows,
        metric=metric,
        baseline=baseline,
        versions=versions,
        lower_is_better=metric.startswith(("cmer", "wmer")),
    )
    selection = rows[0].get("selection_key", "")
    ax.set_title(
        f"{model_name(model)} — {METRIC_TITLES.get(metric, metric)}"
        + (f" — {selection}" if selection else ""),
        fontsize=10,
    )
    _save(fig, output)
    return fig


def plot_approach_deltas(
    rows: list[dict[str, Any]],
    *,
    model: str,
    metric: str = "cmer_micro",
    reference_version: str = "v1",
    output: Path | None = None,
) -> Any:
    """Figure 2 : écart en % vs une version de référence.

    Une barre vers la gauche est une amélioration (moins d'erreurs). La
    référence elle-même est omise : un écart nul n'apprend rien.
    """
    plt = _approach_imports()

    rows = _ok_rows(rows)
    _require_rows(rows, f"{model_name(model)}")
    reference = {
        row["method"]: metric_value(row, metric)
        for row in rows
        if row["prompt_version"] == reference_version
    }
    if not reference:
        raise ValueError(
            f"aucune mesure en {reference_version} : impossible de calculer un écart"
        )

    # Toutes les versions mesurées servent d'échelle de couleurs : v2 doit
    # garder sa couleur d'une figure à l'autre, même quand v1 est absente.
    all_versions = sorted({row["prompt_version"] for row in rows})
    others = [
        row
        for row in rows
        if row["prompt_version"] != reference_version
        and metric_value(row, metric) is not None
        and reference.get(row["method"])
    ]
    _require_rows(others, f"un écart mesurable vs {reference_version}")
    methods = sorted({row["method"] for row in others}, key=lambda m: (m != "approche-a", m))
    versions = sorted({row["prompt_version"] for row in others})

    fig, ax = plt.subplots(figsize=(9, max(3.2, 0.8 * len(methods) + 2.0)), constrained_layout=True)
    height = 0.8 / max(1, len(versions))
    for index, version in enumerate(versions):
        cells: list[tuple[float | None, str]] = []
        for method in methods:
            row = next(
                (r for r in others if r["method"] == method and r["prompt_version"] == version),
                None,
            )
            base = reference.get(method)
            value = metric_value(row or {}, metric)
            if row is None or value is None or not base:
                cells.append((None, "non mesuré"))
            else:
                cells.append(((value - base) / base * 100, f"{(value - base) / base * 100:+.1f}%"))
        positions = [
            position + (index - (len(versions) - 1) / 2) * height
            for position in range(len(methods))
        ]
        values = [value if value is not None else 0.0 for value, _ in cells]
        bars = ax.barh(
            positions,
            values,
            height=height * 0.92,
            label=f"prompt {version}",
            color=version_color(version, all_versions),
        )
        for bar, (value, text) in zip(bars, cells):
            if value is None:
                ax.text(
                    0.0,
                    bar.get_y() + bar.get_height() / 2,
                    text,
                    va="center",
                    ha="center",
                    fontsize=7,
                    color="#777777",
                )
                continue
            ax.text(
                value + (0.6 if value >= 0 else -0.6),
                bar.get_y() + bar.get_height() / 2,
                text,
                va="center",
                ha="left" if value >= 0 else "right",
                fontsize=7,
            )

    ax.axvline(0, color="#555555", linewidth=1)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(f"écart de {metric} vs {reference_version} (%, négatif = mieux)")
    ax.set_title(f"{model_name(model)} — progression par rapport à {reference_version}", fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8)
    _save(fig, output)
    return fig


def plot_approach_documents(
    rows: list[dict[str, Any]],
    *,
    model: str,
    metric: str = "cmer_micro",
    output: Path | None = None,
) -> Any:
    """Figure 3 : chaleur document × système, pour voir d'où vient le gain."""
    plt = _approach_imports()

    rows = _ok_rows(rows)
    _require_rows(rows, f"{model_name(model)}")
    usable = [row for row in rows if row.get("documents_scores")]
    _require_rows(usable, "des scores par document")

    documents = sorted({document_id for row in usable for document_id in row["documents_scores"]})
    labels = [_label(row) for row in usable]
    matrix = [
        [
            row["documents_scores"].get(document_id, {}).get("cmer_system")
            for document_id in documents
        ]
        for row in usable
    ]
    numeric = [[value if value is not None else float("nan") for value in line] for line in matrix]

    fig, ax = plt.subplots(
        figsize=(max(7.0, 0.5 * len(documents) + 3.0), max(3.4, 0.55 * len(usable) + 1.8)),
        constrained_layout=True,
    )
    image = ax.imshow(numeric, aspect="auto", cmap="magma")
    ax.set_xticks(range(len(documents)))
    ax.set_xticklabels(documents, rotation=90, fontsize=6)
    ax.set_yticks(range(len(usable)))
    ax.set_yticklabels(labels, fontsize=8)
    fig.colorbar(image, ax=ax, label=METRIC_TITLES.get(metric, metric))
    ax.set_title(f"{model_name(model)} — cMER par document (plus clair = mieux)", fontsize=10)
    _save(fig, output)
    return fig


def plot_approach_paired(
    rows: list[dict[str, Any]],
    *,
    model: str,
    method: str = "approche-b",
    reference_version: str = "v1",
    output: Path | None = None,
) -> Any:
    """Figure 4 : chaque document entre deux versions, et le décompte.

    Avec peu de documents, c'est la seule figure qui ne masque pas la
    variabilité : une moyenne identique peut cacher cinq gains et cinq pertes.
    """
    plt = _approach_imports()

    rows = [
        row
        for row in _ok_rows(rows)
        if row["method"] == method and row.get("documents_scores")
    ]
    _require_rows(rows, f"{method} avec scores par document")
    reference = next((row for row in rows if row["prompt_version"] == reference_version), None)
    if reference is None:
        mesurees = ", ".join(sorted({row["prompt_version"] for row in rows})) or "aucune"
        raise ValueError(
            f"aucune mesure en {reference_version} pour {method} : impossible "
            f"d'apparier les documents (versions mesurées : {mesurees}). "
            f"Lance {reference_version} dans un `tune` pour obtenir la référence."
        )
    candidates = [row for row in rows if row is not reference]
    _require_rows(candidates, f"une autre version que {reference_version}")
    best = min(
        candidates,
        key=lambda row: metric_value(row, "cmer_micro") or float("inf"),
    )

    common = sorted(set(reference["documents_scores"]) & set(best["documents_scores"]))
    _require_rows(common, "des documents communs entre les deux versions")
    before = [reference["documents_scores"][d]["cmer_system"] for d in common]
    after = [best["documents_scores"][d]["cmer_system"] for d in common]
    wins = sum(1 for b, a in zip(before, after) if a < b)
    losses = sum(1 for b, a in zip(before, after) if a > b)
    ties = len(common) - wins - losses

    fig, ax = plt.subplots(figsize=(9, max(3.4, 0.5 * len(common) + 2.0)), constrained_layout=True)
    for index, (b, a) in enumerate(zip(before, after)):
        better = a < b
        ax.plot([0, 1], [b, a], color="#54a24b" if better else "#e45756", alpha=0.8, linewidth=1.2)
        ax.scatter([0, 1], [b, a], s=12, color="#54a24b" if better else "#e45756")
        ax.text(1.02, a, f"{a:.4f}", fontsize=6, va="center")

    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{method} · {reference_version}", f"{method} · {best['prompt_version']}"], fontsize=9)
    ax.set_xlim(-0.1, 1.25)
    ax.set_ylabel("cMER micro par document (plus bas = mieux)")
    ax.set_title(
        f"{model_name(model)} — {len(common)} document(s) : "
        f"{wins} gagnés, {losses} perdus, {ties} nuls",
        fontsize=10,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    _save(fig, output)
    return fig


def plot_approach_metrics(
    rows: list[dict[str, Any]],
    *,
    model: str,
    baseline: dict[str, Any] | None = None,
    metrics: Iterable[str] | None = None,
    output: Path | None = None,
) -> Any:
    """Figure 5 : mêmes systèmes, une facette par métrique."""
    plt = _approach_imports()

    rows = _ok_rows(rows)
    _require_rows(rows, f"{model_name(model)}")
    metrics = list(metrics or [metric for metric in METRICS if any(metric_value(row, metric) is not None for row in rows)])
    _require_rows(metrics, "des métriques mesurées")
    labels = [_label(row) for row in rows]

    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(max(4.0, 3.4 * len(metrics)), max(3.4, 0.42 * len(rows) + 1.8)),
        constrained_layout=True,
        squeeze=False,
    )
    for ax, metric in zip(axes[0], metrics):
        values = [metric_value(row, metric) or 0.0 for row in rows]
        colors = [
            version_color(row["prompt_version"], sorted({r["prompt_version"] for r in rows}))
            for row in rows
        ]
        bars = ax.barh(range(len(rows)), values, color=colors)
        # réserve la place de l'étiquette numérique et de la ligne de baseline
        baseline_value = metric_value(baseline or {}, metric)
        widest = max(values + ([baseline_value] if baseline_value else [0.0]))
        ax.set_xlim(0.0, (widest or 1.0) * 1.28)
        for bar, value in zip(bars, values):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {value:.4f}", va="center", fontsize=6)
        if baseline_value is not None:
            ax.axvline(baseline_value, color=BASELINE_COLOR, linestyle="--", linewidth=1)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(labels if metric == metrics[0] else [], fontsize=7)
        ax.invert_yaxis()
        ax.set_title(METRIC_TITLES.get(metric, metric), fontsize=8)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)

    fig.suptitle(f"{model_name(model)} — métriques officielles", fontsize=10)
    _save(fig, output)
    return fig


def _trace_path(runs_dir: Path, row: dict[str, Any]) -> Path | None:
    """Retrouve les traces d'un run.

    Le nom du dossier suit `slugify_model__methode__digest__selection
    __generation` (voir `cli.py`). On essaie la reconstruction exacte, puis un
    glob tolérant pour ne pas dépendre d'un détail de format.

    Un résultat final n'a pas ce dossier : `predict` écrit ses traces à plat
    dans `runs/<tag>/traces/`. Le chemin exact est alors porté par la ligne,
    résolu depuis le manifeste.
    """
    custom = row.get("trace_path")
    if custom and Path(custom).exists():
        return Path(custom)
    selection = selection_slug(row.get("selection") or {}) or row.get("selection_key", "")
    suffix = f"__{row['generation']}" if row.get("generation") else ""
    stem = f"{slugify_model(row['model'])}__{row['method']}__{row['prompt_digest']}__{selection}{suffix}"
    candidate = runs_dir / stem / "traces.json"
    if candidate.exists():
        return candidate
    matches = sorted(runs_dir.glob(f"*__{row['method']}__{row['prompt_digest']}__{selection}*/traces.json"))
    return matches[-1] if matches else None


def _trace_summary(path: Path) -> dict[str, Any]:
    """Agrège la couverture d'un run B et les raisons de refus."""
    traces = json.loads(path.read_text(encoding="utf-8"))
    coverage = {"detectes": 0, "proposes": 0, "verifies": 0, "appliques": 0, "ignores": 0}
    reasons: dict[str, int] = defaultdict(int)
    for trace in traces:
        for key in coverage:
            coverage[key] += int((trace.get("couverture") or {}).get(key, 0) or 0)
        for skipped in trace.get("skipped") or []:
            if isinstance(skipped, dict):
                reasons[str(skipped.get("raison", "sans raison"))] += 1
        if trace.get("sortie_anticipee"):
            reasons[f"arrêt : {trace['sortie_anticipee']}"] += 1
    return {"coverage": coverage, "reasons": dict(reasons), "documents": len(traces)}


def plot_approach_pipeline(
    rows: list[dict[str, Any]],
    *,
    model: str,
    runs_dir: Path | None = None,
    method: str = "approche-b",
    output: Path | None = None,
) -> Any:
    """Figure 6 : ce que devient chaque candidat détecté, par version.

    Lit les traces, pas les scores : on voit où la chaîne perd des corrections
    (détecté sans proposition, refus de vérification, occurrence ambiguë).
    """
    plt = _approach_imports()

    runs_dir = Path(runs_dir or PROJECT_ROOT / "runs" / "tuning")
    rows = [
        row
        for row in _ok_rows(rows)
        if row["method"] == method and row.get("prompt_digest")
    ]
    _require_rows(rows, f"{method} avec digest de prompt")

    summaries: list[tuple[str, dict[str, Any]]] = []
    for row in rows:
        path = _trace_path(runs_dir, row)
        if path is None:
            continue
        summaries.append((row["prompt_version"], _trace_summary(path)))
    _require_rows([item for item in summaries], f"des traces pour {method}")

    stages = ["detectes", "proposes", "verifies", "appliques"]
    stage_labels = ["détectés", "proposés", "vérifiés", "appliqués"]
    versions = [version for version, _ in summaries]
    width = 0.8 / len(summaries)

    fig, ax = plt.subplots(figsize=(9, max(3.4, 0.6 * len(summaries) + 2.2)), constrained_layout=True)
    for index, (version, summary) in enumerate(summaries):
        values = [summary["coverage"].get(stage, 0) for stage in stages]
        bars = ax.bar(
            [position + (index - (len(summaries) - 1) / 2) * width for position in range(len(stages))],
            values,
            width=width,
            color=version_color(version, versions),
            label=f"prompt {version}",
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                str(value),
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(stage_labels, fontsize=9)
    ax.set_ylabel("candidats cumulés sur la sélection")
    ax.set_title(f"{model_name(model)} — chaîne de l'approche B (traces)", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8)
    _save(fig, output)
    return fig


def plot_approach_refusals(
    rows: list[dict[str, Any]],
    *,
    model: str,
    runs_dir: Path | None = None,
    method: str = "approche-b",
    output: Path | None = None,
) -> Any:
    """Figure 6 bis : pourquoi une correction vérifiée n'est pas appliquée."""
    plt = _approach_imports()

    runs_dir = Path(runs_dir or PROJECT_ROOT / "runs" / "tuning")
    rows = [
        row
        for row in _ok_rows(rows)
        if row["method"] == method and row.get("prompt_digest")
    ]
    _require_rows(rows, f"{method} avec digest de prompt")

    summaries = []
    for row in rows:
        path = _trace_path(runs_dir, row)
        if path is not None:
            summaries.append((row["prompt_version"], _trace_summary(path)))
    _require_rows(summaries, "des traces avec refus")

    reasons: list[str] = []
    for _, summary in summaries:
        for reason in summary["reasons"]:
            if reason not in reasons:
                reasons.append(reason)
    if not reasons:
        raise ValueError(
            f"aucun refus à afficher pour {method} : toutes les corrections "
            "ont été appliquées ou aucune n'a été proposée."
        )

    def _total(reason: str) -> int:
        return max(
            (s["reasons"].get(reason, 0) for _, s in summaries),
            default=0,
        )

    reasons.sort(key=lambda reason: -_total(reason))

    fig, ax = plt.subplots(figsize=(9, max(3.0, 0.5 * len(reasons) + 2.0)), constrained_layout=True)
    height = 0.8 / len(summaries)
    versions = [version for version, _ in summaries]
    for index, (version, summary) in enumerate(summaries):
        values = [summary["reasons"].get(reason, 0) for reason in reasons]
        positions = [position + (index - (len(summaries) - 1) / 2) * height for position in range(len(reasons))]
        bars = ax.barh(positions, values, height=height * 0.92, color=version_color(version, versions), label=f"prompt {version}")
        for bar, value in zip(bars, values):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {value}", va="center", fontsize=7)

    ax.set_yticks(range(len(reasons)))
    ax.set_yticklabels(reasons, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("candidats")
    ax.set_title(f"{model_name(model)} — corrections non appliquées ({method})", fontsize=10)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8)
    _save(fig, output)
    return fig


def plot_approach_matrix(
    inventory: list[dict[str, Any]],
    *,
    model: str,
    output: Path | None = None,
) -> Any:
    """Figure 7 : quels couples (approche, version) sont réellement mesurés."""
    plt = _approach_imports()

    _require_rows(inventory, f"l'inventaire de {model_name(model)}")
    methods = sorted(
        {item["method"] for item in inventory}, key=lambda m: (m != "approche-a", m)
    )
    versions = sorted({item["prompt_version"] for item in inventory})
    state = {(item["method"], item["prompt_version"]): item for item in inventory}
    codes = {"mesuré": 2.0, "échec": 1.0, "absent": 0.0}

    matrix = [
        [
            codes.get(state.get((method, version), {}).get("state", "absent"), 0.0)
            for version in versions
        ]
        for method in methods
    ]
    fig, ax = plt.subplots(figsize=(max(4.0, 1.3 * len(versions) + 2.0), max(2.6, 0.8 * len(methods) + 1.8)), constrained_layout=True)
    ax.imshow(matrix, cmap="RdYlGn", vmin=0.0, vmax=2.0, aspect="auto")
    for row_index, method in enumerate(methods):
        for column_index, version in enumerate(versions):
            item = state.get((method, version), {})
            text = item.get("state", "absent")
            if item.get("state") == "mesuré" and item.get("cmer_micro") is not None:
                text = f"{item['cmer_micro']:.4f}"
            ax.text(column_index, row_index, text, ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(versions)))
    ax.set_xticklabels(versions, fontsize=9)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=9)
    ax.set_title(f"{model_name(model)} — couverture des mesures", fontsize=10)
    _save(fig, output)
    return fig
