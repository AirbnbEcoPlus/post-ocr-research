"""Outils de comparaison des approches et des versions de prompts.

Ces fonctions lisent les fichiers de résultat (`results/tuning/*.json`) et les
traces (`runs/tuning/*/traces.json`) sans jamais re-scorer : les scores
viennent du scorer officiel, une seule fois, au moment du run.

Le notebook `04_comparer_approches.ipynb` et `python -m ocr_repair plot
--scope approaches` ne sont que des façades sur ces fonctions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .io import slugify_model
from .prompts import covers
from .summary import SUMMARY_FILES, selection_slug

METRICS = (
    "cmer_micro",
    "cmer_macro",
    "wmer_micro",
    "wmer_macro",
    "pref_score_cmer_macro",
)

METRIC_TITLES = {
    "cmer_micro": "cMER micro (plus bas = mieux)",
    "cmer_macro": "cMER macro (plus bas = mieux)",
    "wmer_micro": "wMER micro (plus bas = mieux)",
    "wmer_macro": "wMER macro (plus bas = mieux)",
    "pref_score_cmer_macro": "pref_score cMER macro (plus haut = mieux)",
}

# Une couleur stable par version, pour suivre la même version d'une figure à
# l'autre. Au-delà de six versions, on recycle dans l'ordre.
VERSION_COLORS = (
    "#4c78a8",
    "#f58518",
    "#54a24b",
    "#b279a2",
    "#e45756",
    "#72b7b2",
)
BASELINE_COLOR = "#9aa0a6"


def model_name(model: str) -> str:
    """Nom court du modèle : dernier segment, suffixe de backend retiré.

    `openrouter/qwen/qwen3.5-9b` donne `qwen3.5-9b` : le préfixe fournisseur ne
    s'affiche jamais dans un graphe.
    """
    short = str(model or "").split("/")[-1].removesuffix("-mlx")
    return short or str(model or "")


def version_color(version: str, versions: Iterable[str]) -> str:
    """Couleur stable d'une version, indexée sur la liste demandée."""
    ordered = list(versions)
    try:
        index = ordered.index(version)
    except ValueError:
        index = len(ordered)
    return VERSION_COLORS[index % len(VERSION_COLORS)]


def metric_value(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if value in (None, "", "None"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _metric_block(scores: dict[str, Any]) -> dict[str, Any]:
    averaged = scores.get("averaged_scores") or {}
    block: dict[str, Any] = {}
    for metric in METRICS:
        value = averaged.get(metric)
        if not isinstance(value, (list, tuple)) or not value:
            continue
        block[metric] = float(value[0])
        if len(value) >= 2:
            block[f"{metric}_lo"] = float(value[1])
        if len(value) >= 3:
            block[f"{metric}_hi"] = float(value[2])
    return block


def _documents(scores: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("document_id")): {
            "cmer_system": item.get("cmer_system"),
            "cmer_baseline": item.get("cmer_baseline"),
        }
        for item in scores.get("per_document") or []
        if isinstance(item, dict)
    }


def load_run_payload(path: Path) -> dict[str, Any] | None:
    """Charge un fichier de résultat, ou None si ce n'est pas un run."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(payload, dict) or "system" not in payload:
        return None
    return payload


def approach_runs(
    results_dir: Path,
    *,
    model: str | None = None,
    selection: str | None = None,
) -> list[dict[str, Any]]:
    """Tous les runs exploitables, aplatis pour les graphes.

    Un même `(méthode, version)` peut avoir plusieurs fichiers : un échec puis
    un rerun réussi, ou une génération différente. On garde un succès avant un
    échec, puis la date la plus récente. La baseline est écartée : elle a son
    propre chargement (`load_baseline`).
    """
    results_dir = Path(results_dir)
    candidates: dict[tuple[Any, ...], dict[str, Any]] = {}

    for path in sorted(results_dir.glob("*.json")):
        if path.name in SUMMARY_FILES:
            continue
        payload = load_run_payload(path)
        if payload is None:
            continue
        method = str(payload.get("method", ""))
        if not method or method == "baseline":
            continue
        payload_model = str(payload.get("model", ""))
        if model and payload_model != model:
            continue
        payload_selection = selection_slug(payload.get("selection") or {})
        if selection and payload_selection != selection:
            continue

        generation = payload.get("generation") or {}
        status = str(payload.get("status", ""))
        error = payload.get("error")
        scores = payload.get("scores") or {}
        row: dict[str, Any] = {
            "path": str(path),
            "run_id": str(payload.get("run_id", "")),
            "created_at": str(payload.get("created_at", "")),
            "model": payload_model,
            "model_short": model_name(payload_model),
            "method": method,
            "prompt_version": str(payload.get("prompt_version", "")),
            "prompt_digest": str(payload.get("prompt_digest", "")),
            "generation": str(generation.get("key", "")),
            "max_tokens": generation.get("max_tokens"),
            "selection_key": payload_selection,
            "selection": payload.get("selection") or {},
            "split": str(payload.get("split", "")),
            "status": status,
            "ok": not error and status != "échec" and bool(scores),
            "error": str(error or ""),
            "documents": len(scores.get("per_document") or []),
            "documents_scores": _documents(scores),
            **_metric_block(scores),
        }
        key = (row["method"], row["prompt_version"])
        previous = candidates.get(key)
        if previous is None or _preferred(row, previous):
            candidates[key] = row

    rows = list(candidates.values())
    order = {"approche-a": 0, "approche-b": 1}
    return sorted(
        rows,
        key=lambda row: (
            order.get(row["method"], 9),
            row["prompt_version"],
        ),
    )


def _preferred(candidate: dict[str, Any], previous: dict[str, Any]) -> bool:
    """Un succès bat un échec ; à égalité, le plus récent gagne."""
    if candidate.get("ok") != previous.get("ok"):
        return bool(candidate.get("ok"))
    return str(candidate.get("created_at", "")) >= str(previous.get("created_at", ""))


def load_baseline(
    results_dir: Path, *, selection: str | None = None
) -> dict[str, Any] | None:
    """Baseline « OCR brut » de la sélection, si elle a été mesurée."""
    results_dir = Path(results_dir)
    candidates: list[dict[str, Any]] = []
    for path in sorted(results_dir.glob("baseline__*.json")):
        payload = load_run_payload(path)
        if payload is None:
            continue
        key = selection_slug(payload.get("selection") or {})
        if selection and key != selection:
            continue
        row = {
            "model": "baseline",
            "model_short": "baseline OCR",
            "method": "baseline",
            "prompt_version": "",
            "selection_key": key,
            "created_at": str(payload.get("created_at", "")),
            "status": str(payload.get("status", "")),
            "ok": bool(payload.get("scores")),
            "documents_scores": _documents(payload.get("scores") or {}),
            **_metric_block(payload.get("scores") or {}),
        }
        if row["ok"]:
            candidates.append(row)
    if not candidates:
        return None
    return max(candidates, key=lambda row: row["created_at"])


def load_final_runs(
    final_dir: Path,
    *,
    model: str | None = None,
) -> list[dict[str, Any]]:
    """Charge `results/final/*.json` au même format qu'`approach_runs`.

    Les graphes de comparaison travaillent sur des lignes aplaties ; les scores
    finaux (produits par `score --final`) contiennent les mêmes informations,
    mais sous une autre forme et sans certains champs de run (`model`,
    `prompt_version`, `selection`). On les reconstruit depuis le système
    enregistré dans le fichier d'hypothèse, au format
    `modele|methode|version|generation`.

    Un fichier final porte sur `test` : les documents ne sont pas les mêmes
    que dans `train`. Les figures restent lisibles, mais une comparaison
    chiffrée avec le réglage n'aurait pas de sens.
    """
    final_dir = Path(final_dir)
    rows: list[dict[str, Any]] = []
    for path in sorted(final_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(payload, dict):
            continue
        scores = payload.get("scores") or {}
        table = payload.get("table") or []
        systems = [str(item) for item in payload.get("systems") or []] or ["inconnu"]
        # `cmd_score` évalue toujours sous la clé `system`, quel que soit le
        # libellé longue forme enregistré dans `systems`.
        detail = scores.get("system") or {}
        manifest = _final_manifest(final_dir, payload)
        # `cmd_predict` écrit un fichier d'hypothèse par couple (méthode,
        # modèle), donc un score final ne peut désigner qu'une seule sortie.
        output = (manifest or {}).get("output") or {}

        for system in systems:
            # modele|methode|version|generation
            parts = system.split("|")
            system_model = parts[0] if parts else ""
            method = parts[1] if len(parts) > 1 else ""
            version = parts[2] if len(parts) > 2 else ""
            generation = parts[3] if len(parts) > 3 else ""
            if model and not _same_model(system_model, model):
                continue
            # Le rapport de `score` range les métriques sous la clé `system`,
            # pas sous le libellé longue forme `modele|methode|version`.
            block = _metric_block(detail)
            if not block:
                block = _metric_block_per_system(scores, system, table)
            digest = str((manifest or {}).get("digest") or "")
            trace_path = output.get("traces")
            rows.append(
                {
                    "path": str(path),
                    "run_id": f"final:{path.stem}",
                    "created_at": str(payload.get("created_at", "")),
                    "model": system_model,
                    "model_short": model_name(system_model),
                    "method": method,
                    "prompt_version": version,
                    "prompt_digest": digest,
                    "generation": generation,
                    "selection_key": "test",
                    "selection": {},
                    "split": "test",
                    "status": str(payload.get("status", "")),
                    "ok": bool(block),
                    "error": "",
                    "documents": int(payload.get("evaluated_documents") or 0),
                    "documents_scores": _documents(detail),
                    "trace_path": str(trace_path) if trace_path else "",
                    "final": True,
                    **block,
                }
            )
    return rows


def _final_manifest(
    final_dir: Path, payload: dict[str, Any]
) -> dict[str, Any] | None:
    """Retrouve le manifeste de `predict` qui a produit une hypothèse.

    C'est la seule source du `prompt_digest` et du chemin des traces pour un
    résultat final : le fichier de score ne les enregistre pas. On apparie sur
    le chemin exact de l'hypothèse, tel qu'il est écrit dans `outputs`.
    """
    hypothesis = str(payload.get("hypothesis") or "")
    if not hypothesis:
        return None
    runs_dir = Path(final_dir).parent.parent / "runs"
    # Le score enregistre l'hypothèse telle qu'elle a été passée au CLI, donc
    # souvent en relatif ; le manifeste écrit un chemin absolu. On compare les
    # deux après résolution, sinon aucun manifeste n'est retrouvé.
    wanted = Path(hypothesis)
    if not wanted.is_absolute():
        wanted = Path(final_dir).parent.parent / wanted
    wanted = wanted.resolve()
    for path in sorted(runs_dir.glob("*/manifest.json")):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(manifest, dict):
            continue
        for output in manifest.get("outputs") or []:
            if not isinstance(output, dict):
                continue
            if Path(str(output.get("predictions") or "")).resolve() != wanted:
                continue
            return {
                "path": str(path),
                "digest": str(
                    output.get("prompt_digest")
                    or manifest.get("prompt_digest")
                    or ""
                ),
                "output": output,
            }
    return None


def load_final_baseline(final_dir: Path) -> dict[str, Any] | None:
    """Baseline OCR de `results/final/`, telle que `score --final` l'écrit.

    Le score final contient une entrée `baseline-ocr` : la ligne pointillée des
    graphes peut donc être tracée sans relancer quoi que ce soit.
    """
    final_dir = Path(final_dir)
    candidates: list[dict[str, Any]] = []
    for path in sorted(final_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(payload, dict):
            continue
        scores = payload.get("scores") or {}
        detail = scores.get("baseline-ocr") or {}
        block = _metric_block(detail)
        if not block:
            continue
        candidates.append(
            {
                "model": "baseline",
                "model_short": "baseline OCR",
                "method": "baseline",
                "prompt_version": "",
                "selection_key": "test",
                "created_at": str(payload.get("created_at", "")),
                "status": str(payload.get("status", "")),
                "ok": True,
                "documents_scores": _documents(detail),
                **block,
            }
        )
    if not candidates:
        return None
    return max(candidates, key=lambda row: row["created_at"])


def final_inventory(
    rows: list[dict[str, Any]],
    *,
    methods: Iterable[str],
    versions: Iterable[str],
) -> list[dict[str, Any]]:
    """Même inventaire que `approach_inventory`, mais sur les scores finaux."""
    index = {(row["method"], row["prompt_version"]): row for row in rows}
    inventory: list[dict[str, Any]] = []
    for method in methods:
        for version in versions:
            if not covers(version, method):
                continue
            row = index.get((method, version))
            if row is None:
                state = "absent"
            elif row["ok"]:
                state = "mesuré"
            else:
                state = "échec"
            inventory.append(
                {
                    "method": method,
                    "prompt_version": version,
                    "state": state,
                    "error": row["error"] if row else "",
                    "generation": row["generation"] if row else "",
                    "documents": row["documents"] if row else 0,
                    "cmer_micro": row.get("cmer_micro") if row else None,
                }
            )
    return inventory


def _same_model(candidate: str, wanted: str) -> bool:
    """Compare deux identifiants de modèle, en tolérant le préfixe fournisseur."""
    return candidate == wanted or model_name(candidate) == model_name(wanted)


def _metric_block_per_system(
    scores: dict[str, Any],
    system: str,
    table: list[dict[str, Any]],
) -> dict[str, Any]:
    """Métriques d'un système dans un rapport `score --final`.

    Le rapport contient une entrée par système (clé = libellé). On la lit si
    elle existe, sinon on retombe sur `table` (ligne aplatie) qui porte déjà
    les valeurs et les bornes.
    """
    entry = scores.get(system) if isinstance(scores, dict) else None
    if isinstance(entry, dict) and entry.get("averaged_scores"):
        return _metric_block(entry)
    for row in table:
        if not isinstance(row, dict):
            continue
        if str(row.get("system", "")) != system:
            continue
        block: dict[str, Any] = {}
        for metric in METRICS:
            value = row.get(metric)
            if value in (None, ""):
                continue
            block[metric] = float(value)
            for bound, suffix in (("lo", "lo"), ("hi", "hi")):
                extra = row.get(f"{metric}_{bound}")
                if extra not in (None, ""):
                    block[f"{metric}_{suffix}"] = float(extra)
        return block
    return {}


def approach_inventory(
    results_dir: Path,
    *,
    model: str,
    methods: Iterable[str],
    versions: Iterable[str],
    selection: str | None = None,
) -> list[dict[str, Any]]:
    """État de chaque couple (méthode, version) : mesuré, échec ou absent.

    C'est ce qui évite de lire un graphe en croyant qu'une barre manquante est
    une mauvaise performance. Les couples qu'une version ne couvre pas (`v4`
    pour l'approche A) sont omis : ils ne peuvent pas être mesurés.
    """
    runs = approach_runs(results_dir, model=model, selection=selection)
    index = {(row["method"], row["prompt_version"]): row for row in runs}
    inventory: list[dict[str, Any]] = []
    for method in methods:
        for version in versions:
            if not covers(version, method):
                # v4 n'existe que pour l'approche B : ce n'est pas une case
                # manquante, c'est une case qui ne peut pas exister.
                continue
            row = index.get((method, version))
            if row is None:
                state = "absent"
            elif row["ok"]:
                state = "mesuré"
            else:
                state = "échec"
            inventory.append(
                {
                    "method": method,
                    "prompt_version": version,
                    "state": state,
                    "error": row["error"] if row else "",
                    "generation": row["generation"] if row else "",
                    "documents": row["documents"] if row else 0,
                    "cmer_micro": row.get("cmer_micro") if row else None,
                }
            )
    return inventory


def approach_selections(results_dir: Path, *, model: str | None = None) -> list[str]:
    """Sélections disponibles pour un modèle, triées."""
    return sorted(
        {
            row["selection_key"]
            for row in approach_runs(results_dir, model=model)
            if row["selection_key"]
        }
    )


def _paired_documents(
    rows: list[dict[str, Any]], metric: str = "cmer_micro"
) -> dict[str, dict[str, float]]:
    """cMER par document pour chaque libellé de système compatible.

    Seuls les documents présents partout sont gardés : comparer des moyennes
    sur des documents différents n'a pas de sens.
    """
    usable = [row for row in rows if row.get("documents_scores")]
    if not usable:
        return {}
    common: set[str] | None = None
    for row in usable:
        documents = set(row["documents_scores"])
        common = documents if common is None else common & documents
    if not common:
        return {}
    return {
        row["model_short"] + "|" + row["method"] + "|" + row["prompt_version"]: {
            document_id: float(row["documents_scores"][document_id]["cmer_system"])
            for document_id in sorted(common)
            if row["documents_scores"][document_id].get("cmer_system") is not None
        }
        for row in usable
    }


def approach_report(
    results_dir: Path,
    *,
    model: str,
    selection: str | None = None,
    methods: Iterable[str] = ("approche-a", "approche-b"),
    versions: Iterable[str] = ("v1", "v2", "v3", "v4"),
) -> dict[str, Any]:
    """Tout ce qu'un notebook ou le CLI ont besoin de savoir, en une fois."""
    selections = approach_selections(results_dir, model=model)
    if selection is None and selections:
        selection = selections[-1]
    rows = approach_runs(results_dir, model=model, selection=selection)
    final_dir = Path(results_dir).parent / "final"
    final_rows = load_final_runs(final_dir, model=model)
    return {
        "model": model,
        "model_short": model_name(model),
        "selection": selection,
        "selections": selections,
        "rows": rows,
        "baseline": load_baseline(results_dir, selection=selection),
        "final_rows": final_rows,
        "final_baseline": load_final_baseline(final_dir),
        "final_inventory": final_inventory(
            final_rows, methods=methods, versions=versions
        ),
        "inventory": approach_inventory(
            results_dir,
            model=model,
            methods=methods,
            versions=versions,
            selection=selection,
        ),
        "version_order": sorted(
            {row["prompt_version"] for row in rows}
            | {version for version in versions}
        ),
    }


def format_inventory(inventory: list[dict[str, Any]]) -> str:
    """Tableau texte de la couverture des mesures."""
    lines = [f"{'approche':11} {'version':8} {'état':8} {'cmer':8} détail"]
    for item in inventory:
        value = item.get("cmer_micro")
        rendered = f"{value:.4f}" if value is not None else "—"
        detail = item.get("error") or item.get("generation") or ""
        lines.append(
            f"{item['method']:11} {item['prompt_version']:8} "
            f"{item['state']:8} {rendered:8} {detail[:60]}"
        )
    return "\n".join(lines)


__all__ = [
    "BASELINE_COLOR",
    "METRICS",
    "METRIC_TITLES",
    "VERSION_COLORS",
    "approach_inventory",
    "approach_report",
    "approach_runs",
    "approach_selections",
    "format_inventory",
    "load_baseline",
    "load_run_payload",
    "metric_value",
    "model_name",
    "version_color",
]
