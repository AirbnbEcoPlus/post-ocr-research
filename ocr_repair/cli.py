"""Interface en ligne de commande : tune, predict, score."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from .evaluate import (
    ensure_scorable,
    evaluate_all,
    format_table,
    rows_from_report,
    score,
)
from .io import (
    PROJECT_ROOT,
    SPLITS,
    document_id,
    find_reference,
    load_jsonl,
    save_json,
    save_jsonl,
    sha256_file,
    slugify_model,
    submission_name,
    with_output,
)
from .methods import METHODS, run_method
from .omniroute import (
    DEFAULT_API_KEY,
    DEFAULT_BASE_URL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_RETRIES,
    OmniRouteClient,
    OmniRouteError,
)
from .prompts import (
    DEFAULT_PROMPT_VERSION,
    covers,
    prompt_digest,
    versions,
)
from .summary import rebuild_global, result_row, selection_slug, write_rows


def _timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _command_line() -> str:
    """Commande reproductible, sans exposer une clé API dans les manifestes."""
    parts: list[str] = []
    redact_next = False
    for part in sys.argv:
        if redact_next:
            parts.append("***")
            redact_next = False
        elif part == "--api-key":
            parts.append(part)
            redact_next = True
        elif part.startswith("--api-key="):
            parts.append("--api-key=***")
        else:
            parts.append(part)
    return " ".join(parts)


def _values(values: list[str] | None, default: list[str]) -> list[str]:
    items: list[str] = []
    for value in values or []:
        items.extend(part.strip() for part in value.split(",") if part.strip())
    deduplicated = list(dict.fromkeys(items or default))
    return deduplicated


def _validate_methods(methods: Iterable[str]) -> list[str]:
    methods = list(methods)
    unknown = [method for method in methods if method not in METHODS]
    if unknown:
        raise SystemExit(
            f"méthode(s) inconnue(s): {', '.join(unknown)} "
            f"(attendu: {', '.join(METHODS)})"
        )
    return methods


def _prompt_versions(args: argparse.Namespace) -> list[str]:
    """Versions demandées, validées et dédoublonnées.

    `--prompt-version v1,v2` et `--prompt-versions v1,v2` sont équivalents :
    on découpe aussi la valeur par défaut, qui est une chaîne simple.
    """
    requested = _values(
        getattr(args, "prompt_versions", None) or [args.prompt_version], []
    )
    known = versions()
    unknown = [version for version in requested if version not in known]
    if unknown:
        raise SystemExit(
            f"version(s) de prompt inconnue(s): {', '.join(unknown)} "
            f"(attendu: {', '.join(known)})"
        )
    return requested


def _check_prompt_coverage(
    methods: Iterable[str], prompt_versions: Iterable[str]
) -> list[tuple[str, str]]:
    """Couples (méthode, version) réellement exécutables.

    v4 ne couvre pas l'approche A : le couple est sauté avec un message, sauf
    si la version a été demandée seule, auquel cas c'est une erreur.
    """
    pairs: list[tuple[str, str]] = []
    method_list = list(methods)
    version_list = list(prompt_versions)
    for method in method_list:
        if method == "baseline":
            continue
        for version in version_list:
            if covers(version, method):
                pairs.append((method, version))
            elif method_list == [method] and version_list == [version]:
                raise SystemExit(
                    f"{method} n'existe pas en {version} : la version {version} "
                    "ne couvre que l'approche B"
                )
            else:
                print(
                    f"{method} ignoré en {version} (version réservée à "
                    "l'approche B)",
                    file=sys.stderr,
                    flush=True,
                )
    return pairs


def _json_object(value: str) -> dict[str, Any]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError(f"JSON invalide : {error}") from error
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("--extra-body doit être un objet JSON")
    return parsed


def _generation_slug(args: argparse.Namespace) -> str:
    parts: list[str] = []
    if getattr(args, "no_think", False):
        parts.append("nothink")
    max_tokens = getattr(args, "max_tokens", None)
    if max_tokens is not None and max_tokens != DEFAULT_MAX_TOKENS:
        parts.append(f"max{max_tokens}")
    extra = getattr(args, "extra_body", None)
    if extra:
        digest = hashlib.sha256(
            json.dumps(extra, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:6]
        parts.append(f"extra{digest}")
    return "-".join(parts)


def _generation_config(args: argparse.Namespace, key: str | None = None) -> dict[str, Any]:
    return {
        "key": key or (_generation_slug(args) or "default"),
        "max_tokens": getattr(args, "max_tokens", None),
        "no_think": getattr(args, "no_think", False),
        "extra_body": getattr(args, "extra_body", None) or {},
    }


def _client(args: argparse.Namespace) -> OmniRouteClient:
    cache_dir = None
    if not getattr(args, "no_cache", False):
        cache_dir = getattr(args, "cache_dir", None) or (
            PROJECT_ROOT / "cache" / "omniroute"
        )
    return OmniRouteClient(
        base_url=args.endpoint
        or os.getenv("OMNIROUTE_BASE_URL")
        or DEFAULT_BASE_URL,
        api_key=args.api_key
        or os.getenv("OMNIROUTE_API_KEY")
        or DEFAULT_API_KEY,
        timeout=args.timeout,
        retries=args.retries,
        cache_dir=cache_dir,
        max_tokens=getattr(args, "max_tokens", None),
        no_think=getattr(args, "no_think", False),
        extra_body=getattr(args, "extra_body", None) or {},
    )


def _load_reference(
    args: argparse.Namespace,
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    path = find_reference(
        args.dataset, args.split, args.language, args.data_root
    )
    records = load_jsonl(path)
    selection: dict[str, Any] = {
        "mode": "all",
        "size": len(records),
        "seed": None,
        "document_ids": [],
    }

    if args.limit is not None:
        if args.limit <= 0:
            raise SystemExit("--limit doit être strictement positif")
        records = records[: args.limit]
        selection = {
            "mode": "limit",
            "size": len(records),
            "seed": None,
            "document_ids": [document_id(record) for record in records],
        }
    elif args.sample is not None:
        if args.sample <= 0:
            raise SystemExit("--sample doit être strictement positif")
        if args.sample > len(records):
            raise SystemExit(
                f"--sample {args.sample} demandé, mais seulement "
                f"{len(records)} documents disponibles"
            )
        indices = sorted(
            random.Random(args.seed).sample(range(len(records)), args.sample)
        )
        records = [records[index] for index in indices]
        selection = {
            "mode": "sample",
            "size": len(records),
            "seed": args.seed,
            "document_ids": [document_id(record) for record in records],
        }

    print(f"Référence : {path} ({len(records)} documents)", flush=True)
    if selection["mode"] != "all":
        print(
            f"Sélection {selection['mode']} : "
            + ", ".join(selection["document_ids"]),
            flush=True,
        )
    return path, records, selection


def _system_id(
    model: str,
    method: str,
    prompt_version: str,
    generation: str = "",
) -> str:
    if method == "baseline":
        return "baseline-ocr"
    label = f"{model}|{method}|{prompt_version}"
    return f"{label}|{generation}" if generation else label


def _predict_one(
    record: dict[str, Any],
    *,
    method: str,
    model: str,
    client: OmniRouteClient | None,
    prompt_version: str,
    system: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Traite un document. Sans état partagé : sûr en concurrence."""
    text = record["ocr_hypothesis"]["transcription_unit"]
    if client is not None:
        client.waits = {}
    outcome = run_method(
        method,
        text,
        client=client,
        model=model,
        prompt_version=prompt_version,
    )
    prediction = with_output(record, outcome.text, system)
    trace = {
        "document_id": document_id(record),
        "input": text,
        "output": outcome.text,
        **outcome.trace,
    }
    if client is not None and client.waits:
        trace["attentes"] = dict(client.waits)
    return prediction, trace


def _predict_records(
    records: list[dict[str, Any]],
    *,
    method: str,
    model: str,
    client: OmniRouteClient | None,
    prompt_version: str,
    workers: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Prédit tous les documents, dans l'ordre d'entrée.

    Les documents sont indépendants : on peut en traiter plusieurs à la fois.
    Les étages d'une même méthode restent en série : l'approche B fait
    `detect` -> `propose` -> `verify` à l'intérieur de `run_method`.

    `workers=1` reproduit exactement l'ancien comportement séquentiel.
    L'ordre des sorties ne dépend pas de l'ordre de complétion : un document
    arrivé en retard reprend sa place, sinon le scoring serait faussé.
    """
    system = _system_id(model, method, prompt_version)
    total = len(records)
    predictions: list[dict[str, Any] | None] = [None] * total
    traces: list[dict[str, Any] | None] = [None] * total

    def handle(index: int, record: dict[str, Any]) -> None:
        prediction, trace = _predict_one(
            record,
            method=method,
            model=model,
            client=client,
            prompt_version=prompt_version,
            system=system,
        )
        predictions[index] = prediction
        traces[index] = trace
        troncatures = trace.get("troncatures") or {}
        prefix = f"  [{index + 1}/{total}] {document_id(record)}"
        if troncatures:
            details = ", ".join(
                f"{stage}={count}" for stage, count in troncatures.items()
            )
            print(
                f"{prefix} — ⚠ réponse incomplète ({details})",
                flush=True,
            )
        else:
            print(prefix, flush=True)

    if workers <= 1 or total <= 1:
        for index, record in enumerate(records):
            handle(index, record)
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(handle, index, record): index
                for index, record in enumerate(records)
            }
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise

    return (
        [item for item in predictions if item is not None],
        [item for item in traces if item is not None],
    )


def _write_summary(
    directory: Path, rows: list[dict[str, Any]]
) -> None:
    write_rows(directory, rows)


def _troncatures_totales(traces: list[dict[str, Any]]) -> dict[str, int]:
    """Somme des objets perdus/coupés sur un run, par étage."""
    totals: dict[str, int] = {}
    for trace in traces:
        for stage, count in (trace.get("troncatures") or {}).items():
            totals[stage] = totals.get(stage, 0) + int(count)
    return totals


def _documents_coupes(traces: list[dict[str, Any]]) -> list[str]:
    return [
        str(trace.get("document_id"))
        for trace in traces
        if trace.get("troncatures")
    ]


def cmd_tune(args: argparse.Namespace) -> None:
    """Réglage : uniquement sur train, jamais présenté comme résultat final."""
    if args.split != "train":
        raise SystemExit(
            "tune ne travaille que sur le split train. "
            "Pour le test, utilise predict --final puis score --final."
        )

    reference_path, reference, selection = _load_reference(args)
    models = _values(args.model, ["ministral-3:3b"])
    methods = _validate_methods(_values(args.method, list(METHODS)))
    prompt_versions = _prompt_versions(args)
    pairs = _check_prompt_coverage(methods, prompt_versions)
    client = _client(args)
    digests = {version: prompt_digest(version) for version in prompt_versions}
    sel_slug = selection_slug(selection)
    gen_slug = _generation_slug(args)
    generation = _generation_config(args)
    run_suffix = f"__{gen_slug}" if gen_slug else ""
    run_id = (
        f"{_timestamp().replace(':', '').replace('-', '')}__{sel_slug}{run_suffix}"
    )

    predictions_dir = args.runs_dir
    rows: list[dict[str, Any]] = []
    run_summary_dir = args.output_dir / "runs" / run_id

    def refresh_global() -> None:
        rebuild_global(args.output_dir, latest_run=run_id)

    # La baseline ne dépend d'aucun modèle : on la mesure toujours, une fois.
    print("baseline-ocr", flush=True)
    predictions, traces = _predict_records(
        reference,
        method="baseline",
        model="baseline",
        client=None,
        prompt_version=args.prompt_version,
        workers=args.workers,
    )
    baseline_result = score(reference, predictions)
    baseline_run_name = f"baseline__{sel_slug}"
    save_jsonl(
        predictions_dir / baseline_run_name / "predictions.jsonl", predictions
    )
    save_json(predictions_dir / baseline_run_name / "traces.json", traces)
    baseline_payload = {
        "status": "réglage",
        "created_at": _timestamp(),
        "run_id": run_id,
        "dataset": args.dataset,
        "split": args.split,
        "language": args.language,
        "limit": args.limit,
        "model": "baseline",
        "method": "baseline",
        "system": "baseline-ocr",
        "prompt_version": args.prompt_version,
        "prompt_digest": digests.get(
            args.prompt_version, prompt_digest(args.prompt_version)
        ),
        "prompts": ",".join(prompt_versions),
        "reference": str(reference_path),
        "selection": selection,
        "generation": {"key": "baseline"},
        "scores": baseline_result,
    }
    save_json(args.output_dir / f"{baseline_run_name}.json", baseline_payload)
    rows.append(result_row(baseline_payload))
    refresh_global()
    print(
        format_table(rows_from_report({"baseline-ocr": baseline_result})),
        flush=True,
    )

    for method, prompt_version in pairs:
        digest = digests[prompt_version]
        suffix = f"__{digest}"
        for model in models:
            label = _system_id(model, method, prompt_version, gen_slug)
            run_name = (
                f"{slugify_model(model)}__{method}{suffix}__{sel_slug}"
                f"{run_suffix}"
            )
            print(f"\n{label}", flush=True)
            try:
                predictions, traces = _predict_records(
                    reference,
                    method=method,
                    model=model,
                    client=client,
                    prompt_version=prompt_version,
                    workers=args.workers,
                )
                result = score(reference, predictions)
            except (OmniRouteError, ValueError) as error:
                print(f"ÉCHEC {label} : {error}", file=sys.stderr, flush=True)
                failure_payload = {
                    "status": "échec",
                    "created_at": _timestamp(),
                    "run_id": run_id,
                    "dataset": args.dataset,
                    "split": args.split,
                    "language": args.language,
                    "limit": args.limit,
                    "model": model,
                    "method": method,
                    "system": label,
                    "prompt_version": prompt_version,
                    "prompt_digest": digest,
                    "prompts": ",".join(prompt_versions),
                    "reference": str(reference_path),
                    "selection": selection,
                    "generation": generation,
                    "error": str(error),
                }
                save_json(
                    args.output_dir / f"{run_name}.json", failure_payload
                )
                rows.append(result_row(failure_payload))
                refresh_global()
                continue

            save_jsonl(
                predictions_dir / run_name / "predictions.jsonl", predictions
            )
            save_json(predictions_dir / run_name / "traces.json", traces)
            troncatures = _troncatures_totales(traces)
            documents_coupes = _documents_coupes(traces)
            if troncatures:
                print(
                    f"ATTENTION {label} : réponses incomplètes sur "
                    f"{len(documents_coupes)} document(s) ({troncatures}). "
                    "Le score porte sur des réponses partielles : vérifie si la "
                    "cause est une coupure ou un objet JSON invalide.",
                    file=sys.stderr,
                    flush=True,
                )
            payload = {
                "status": "réglage",
                "created_at": _timestamp(),
                "run_id": run_id,
                "dataset": args.dataset,
                "split": args.split,
                "language": args.language,
                "limit": args.limit,
                "model": model,
                "method": method,
                "system": label,
                "prompt_version": prompt_version,
                "prompt_digest": digest,
                "prompts": ",".join(prompt_versions),
                "troncatures": troncatures,
                "documents_coupes": documents_coupes,
                "reference": str(reference_path),
                "selection": selection,
                "generation": generation,
                "scores": result,
            }
            save_json(args.output_dir / f"{run_name}.json", payload)
            rows.append(result_row(payload))
            refresh_global()
            print(
                format_table(rows_from_report({label: result})), flush=True
            )

    _write_summary(run_summary_dir, rows)
    rebuild_global(args.output_dir, latest_run=run_id)
    print("\nComparaison (réglage, non final) :")
    print(format_table(rows), flush=True)
    print(f"\nRésumé du run : {run_summary_dir / 'summary.csv'}")
    print(f"Résumé global : {args.output_dir / 'global_summary.csv'}")


def cmd_predict(args: argparse.Namespace) -> None:
    """Produit un fichier de postcorrection conforme au schéma."""
    if args.split in ("test", "masked-test") and not args.final:
        raise SystemExit(
            "sortie sur test : les prompts doivent être figés. "
            "Ajoute --final pour confirmer, ou travaille sur train."
        )
    if args.split == "masked-test" and (
        args.limit is not None or args.sample is not None
    ):
        raise SystemExit(
            "masked-test : une soumission doit couvrir tous les documents. "
            "Retire --limit / --sample."
        )

    reference_path, reference, selection = _load_reference(args)
    if args.split == "test" and selection["mode"] != "all":
        print(
            "ATTENTION : sortie partielle sur test. Pour la scorer, utilise "
            "`score --partial` ; ne la présente pas comme un résultat final.",
            file=sys.stderr,
        )
    models = _values(args.model, ["ministral-3:3b"])
    methods = _validate_methods(_values(args.method, ["approche-a"]))
    if methods == ["baseline"]:
        models = ["baseline"]

    if args.split == "masked-test":
        if not args.team:
            raise SystemExit(
                "masked-test : --team est obligatoire pour le nom de soumission"
            )
        if len(models) != 1 or len(methods) != 1:
            raise SystemExit(
                "masked-test : une soumission = un modèle et une méthode "
                "(utilise un --tag différent par run)"
            )

    tag = args.tag or f"{args.split}-{args.language}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = args.output_dir / tag
    client = _client(args)
    # `predict` accepte plusieurs versions, comme `tune` : `--prompt-version
    # v1,v2` et `--prompt-versions v1,v2` sont équivalents. Chaque couple
    # (méthode, version) produit son propre fichier, donc son propre système.
    prompt_versions = _prompt_versions(args)
    covered = _check_prompt_coverage(methods, prompt_versions)
    versions_by_method: dict[str, list[str]] = {}
    for method, version in covered:
        versions_by_method.setdefault(method, []).append(version)
    for method in methods:
        # La baseline ne dépend pas du prompt : une seule exécution suffit.
        if method == "baseline":
            versions_by_method[method] = [prompt_versions[0]]
    systems = sum(
        len(versions_by_method.get(method, []))
        * (1 if method == "baseline" else len(models))
        for method in methods
    )
    if not systems:
        raise SystemExit(
            "aucune méthode exécutable pour predict avec "
            f"{', '.join(prompt_versions)}"
        )
    if args.split == "masked-test" and systems != 1:
        raise SystemExit(
            "masked-test : une soumission = un modèle et un couple "
            "(méthode, version) ; utilise un --tag différent par run"
        )
    if args.split == "test" and args.final and systems > 1:
        print(
            f"ATTENTION : predict --final produit {systems} systèmes sur test. "
            "Les scorer tous revient à choisir sur test : garde un seul couple "
            "(méthode, version) pour le résultat final, et traite les autres "
            "comme un diagnostic.",
            file=sys.stderr,
            flush=True,
        )
    digests = {version: prompt_digest(version) for version in prompt_versions}
    gen_slug = _generation_slug(args)
    generation = _generation_config(args)
    outputs: list[dict[str, Any]] = []

    for method in methods:
        run_models = ["baseline"] if method == "baseline" else models
        for prompt_version in versions_by_method.get(method, []):
            for model in run_models:
                label = _system_id(
                    model, method, prompt_version, gen_slug
                )
                print(f"\n{label}", flush=True)
                predictions, traces = _predict_records(
                    reference,
                    method=method,
                    model=model,
                    client=client if method != "baseline" else None,
                    prompt_version=prompt_version,
                    workers=args.workers,
                )

                if args.split == "masked-test":
                    filename = submission_name(reference_path, args.team, args.run)
                else:
                    suffix = f"__{gen_slug}" if gen_slug else ""
                    tagged = "" if method == "baseline" else f"__{prompt_version}"
                    filename = (
                        f"{reference_path.stem}__{slugify_model(model)}__"
                        f"{method}{tagged}{suffix}.jsonl"
                    )

                prediction_path = run_dir / "predictions" / filename
                save_jsonl(prediction_path, predictions)

                trace_path = None
                if args.traces:
                    trace_path = run_dir / "traces" / f"{Path(filename).stem}.json"
                    save_json(trace_path, traces)

                outputs.append(
                    {
                        "model": model,
                        "method": method,
                        "system": label,
                        "prompt_version": prompt_version,
                        "prompt_digest": digests[prompt_version],
                        "generation": generation,
                        "predictions": str(prediction_path),
                        "predictions_sha256": sha256_file(prediction_path),
                        "traces": str(trace_path) if trace_path else None,
                        "documents": len(predictions),
                    }
                )

    manifest = {
        "status": "final" if args.final else "réglage",
        "created_at": _timestamp(),
        "command": _command_line(),
        "dataset": args.dataset,
        "split": args.split,
        "language": args.language,
        "limit": args.limit,
        "reference": str(reference_path),
        "selection": selection,
        "reference_sha256": sha256_file(reference_path),
        "prompt_versions": prompt_versions,
        "prompt_digests": digests,
        "prompt_version": (
            prompt_versions[0] if len(prompt_versions) == 1 else None
        ),
        "prompt_digest": (
            digests[prompt_versions[0]] if len(prompt_versions) == 1 else None
        ),
        "generation": generation,
        "endpoint": client.base_url,
        "models": models,
        "methods": methods,
        "team": args.team,
        "run": args.run if args.split == "masked-test" else None,
        "outputs": outputs,
    }
    save_json(run_dir / "manifest.json", manifest)

    print(f"\nSorties dans {run_dir}")
    for output in outputs:
        print(f"  {output['predictions']}")


def cmd_score(args: argparse.Namespace) -> None:
    """Calcule les scores une fois, avec la normalisation officielle."""
    reference = load_jsonl(args.reference)
    hypothesis = load_jsonl(args.hypothesis)

    if args.partial and args.final:
        raise SystemExit(
            "--partial et --final sont incompatibles : un score final doit "
            "couvrir tous les documents de la référence"
        )
    if args.partial:
        hypothesis_ids = {document_id(record) for record in hypothesis}
        reference_ids = {document_id(record) for record in reference}
        unknown = hypothesis_ids - reference_ids
        reference = [
            record
            for record in reference
            if document_id(record) in hypothesis_ids
        ]
        if not reference:
            raise SystemExit(
                "évaluation partielle impossible : aucun document de "
                "l'hypothèse n'existe dans la référence"
            )
        print(
            f"Évaluation partielle : {len(reference)} document(s) de la "
            "référence, alignés sur l'hypothèse",
            flush=True,
        )
        if unknown:
            print(
                f"ATTENTION : {len(unknown)} document(s) de l'hypothèse "
                "absents de la référence sont ignorés",
                file=sys.stderr,
            )

    ensure_scorable(reference)

    if args.final:
        splits = {
            record.get("document_metadata", {}).get("benchmark_dataset_split")
            for record in reference
        }
        if splits != {"test"}:
            raise SystemExit(
                "score final refusé : la référence n'est pas un split test "
                f"({', '.join(sorted(str(item) for item in splits))})"
            )

    systems = sorted(
        {
            str(record.get("ocr_postcorrection_output", {}).get(
                "ocr_postcorrection_system", "inconnu"
            ))
            for record in hypothesis
        }
    )
    if args.final and len(systems) != 1:
        raise SystemExit(
            "score final refusé : plusieurs systèmes/prompts dans le fichier "
            f"({', '.join(systems)})"
        )

    default_name = (
        f"{Path(args.reference).stem}__{Path(args.hypothesis).stem}.json"
    )
    out = args.out or (
        PROJECT_ROOT
        / "results"
        / ("final" if args.final else "scores")
        / default_name
    )
    if args.final and out.exists() and not args.force:
        raise SystemExit(
            f"{out} existe déjà : un résultat final ne se recalcule pas. "
            "Utilise --force si tu assumes de l'écraser."
        )

    report = evaluate_all(
        reference,
        {"system": hypothesis},
        include_baseline=not args.no_baseline,
    )
    rows = rows_from_report(report)
    print(format_table(rows), flush=True)

    missing = report["system"]["missing_documents"]
    if missing:
        message = (
            f"{len(missing)} document(s) de la référence absents de l'hypothèse, "
            "ils seraient comptés comme des sorties vides"
        )
        if args.final:
            raise SystemExit(message + " : score final refusé")
        print(f"ATTENTION : {message}", file=sys.stderr)

    payload = {
        "status": "final" if args.final else "intermédiaire",
        "created_at": _timestamp(),
        "command": _command_line(),
        "reference": str(args.reference),
        "reference_sha256": sha256_file(args.reference),
        "hypothesis": str(args.hypothesis),
        "hypothesis_sha256": sha256_file(args.hypothesis),
        "systems": systems,
        "partial": args.partial,
        "evaluated_documents": len(reference),
        "table": rows,
        "scores": report,
    }
    save_json(out, payload)
    print(f"\nScores enregistrés : {out}", flush=True)


def cmd_plot(args: argparse.Namespace) -> None:
    """Génère un PNG : dernier run, comparaison globale ou approches."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        from .plots import plot_global, plot_latest
    except ModuleNotFoundError as error:
        raise SystemExit(
            "matplotlib absent : installe-le avec `pip install matplotlib`"
        ) from error

    if args.scope == "approaches":
        _cmd_plot_approaches(args)
        return

    output = args.output or (
        args.results_dir.parent / "plots" / f"{args.scope}.png"
    )
    try:
        if args.scope == "latest":
            plot_latest(args.results_dir, output)
        else:
            plot_global(args.results_dir, output)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(f"Graphique : {output}")


def _cmd_plot_approaches(args: argparse.Namespace) -> None:
    from .approach_plots import format_index, plot_approaches

    versions = _values(args.prompt_versions, ["v1", "v2", "v3", "v4"])
    try:
        index = plot_approaches(
            args.results_dir,
            model=args.model,
            selection=args.selection,
            runs_dir=args.runs_dir,
            output_dir=args.output,
            versions=tuple(versions),
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(format_index(index))
    print(f"\nIndex : {args.output or PROJECT_ROOT / 'results' / 'plots' / 'approaches'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ocr_repair",
        description="Post-correction OCR HIPE-OCRepair : moteur unique, "
        "réglage sur train, score final sur test.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_reference_args(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--dataset", default="icdar2017")
        sub.add_argument("--language", default="fr")
        sub.add_argument("--split", default="train", choices=SPLITS)
        sub.add_argument("--data-root", type=Path, default=None)
        selection = sub.add_mutually_exclusive_group()
        selection.add_argument(
            "--limit",
            type=int,
            default=None,
            help="prendre les N premiers documents",
        )
        selection.add_argument(
            "--sample",
            type=int,
            default=None,
            help="tirer N documents au hasard",
        )
        sub.add_argument("--seed", type=int, default=42, help="graine pour --sample")

    def add_model_args(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--model",
            "--models",
            dest="model",
            action="append",
            metavar="MODEL",
            help="modèle(s), répétable ou séparé par des virgules",
        )
        sub.add_argument(
            "--method",
            "--methods",
            dest="method",
            action="append",
            metavar="METHOD",
            help=f"méthode(s) parmi {', '.join(METHODS)}, répétable",
        )
        sub.add_argument("--prompt-version", default=DEFAULT_PROMPT_VERSION)
        sub.add_argument(
            "--prompt-versions",
            action="append",
            metavar="V1,V2",
            help="versions à comparer (répétable ou séparé par des virgules), "
            f"ex. v1,v2,v3,v4 ; défaut : {DEFAULT_PROMPT_VERSION}",
        )

    def add_endpoint_args(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--endpoint", default=None)
        sub.add_argument("--api-key", default=None)
        sub.add_argument("--timeout", type=int, default=300)
        sub.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
        sub.add_argument(
            "--workers",
            type=int,
            default=4,
            help="documents traités en parallèle (1 = séquentiel, défaut 4). "
            "Monter 3-4 pour un modèle OpenRouter : au-delà, risque de 429.",
        )
        sub.add_argument("--cache-dir", type=Path, default=None)
        sub.add_argument("--no-cache", action="store_true")
        sub.add_argument(
            "--max-tokens",
            type=int,
            default=DEFAULT_MAX_TOKENS,
            help=f"plafond de génération (défaut : {DEFAULT_MAX_TOKENS})",
        )
        sub.add_argument(
            "--no-think",
            action="store_true",
            help="désactive le raisonnement via reasoning_effort=none "
            "(Qwen3.5 et compatibles)",
        )
        sub.add_argument(
            "--extra-body",
            type=_json_object,
            default=None,
            metavar="JSON",
            help="champs supplémentaires pour /chat/completions, ex. "
            '\'{"chat_template_kwargs": {"enable_thinking": false}}\'',
        )

    tune = subparsers.add_parser(
        "tune", help="régler les prompts et comparer les modèles sur train"
    )
    add_reference_args(tune)
    add_model_args(tune)
    add_endpoint_args(tune)
    tune.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "results" / "tuning"
    )
    tune.add_argument(
        "--runs-dir", type=Path, default=PROJECT_ROOT / "runs" / "tuning"
    )
    tune.set_defaults(func=cmd_tune)

    predict = subparsers.add_parser(
        "predict", help="produire un fichier de postcorrection"
    )
    add_reference_args(predict)
    add_model_args(predict)
    add_endpoint_args(predict)
    predict.add_argument("--tag", default=None, help="nom du dossier de run")
    predict.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "runs"
    )
    predict.add_argument("--team", default=None, help="team name pour la soumission")
    predict.add_argument("--run", default="run1", help="run1, run2 ou run3")
    predict.add_argument(
        "--final",
        action="store_true",
        help="confirme que les prompts sont figés (obligatoire sur test)",
    )
    predict.add_argument(
        "--no-traces",
        dest="traces",
        action="store_false",
        help="ne pas écrire les traces de correction",
    )
    predict.set_defaults(func=cmd_predict, traces=True)

    score_cmd = subparsers.add_parser(
        "score", help="scorer un fichier de postcorrection"
    )
    score_cmd.add_argument("--reference", type=Path, required=True)
    score_cmd.add_argument("--hypothesis", type=Path, required=True)
    score_cmd.add_argument("--out", type=Path, default=None)
    score_cmd.add_argument(
        "--no-baseline",
        action="store_true",
        help="ne pas inclure la baseline OCR brut",
    )
    score_cmd.add_argument(
        "--partial",
        action="store_true",
        help="restreindre la référence aux documents présents dans l'hypothèse",
    )
    score_cmd.add_argument(
        "--final",
        action="store_true",
        help="résultat final : refuse d'écraser un score existant",
    )
    score_cmd.add_argument(
        "--force", action="store_true", help="écrase un score final existant"
    )
    score_cmd.set_defaults(func=cmd_score)

    plot_cmd = subparsers.add_parser(
        "plot", help="générer un graphe du dernier run, global, ou par approche"
    )
    plot_cmd.add_argument(
        "--scope", choices=["latest", "global", "approaches"], default="latest"
    )
    plot_cmd.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "tuning",
    )
    plot_cmd.add_argument(
        "--runs-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "tuning",
        help="racine des traces (scope approaches)",
    )
    plot_cmd.add_argument("--output", type=Path, default=None)
    plot_cmd.add_argument(
        "--model",
        default="openrouter/qwen/qwen3.5-9b",
        help="modèle comparé pour --scope approaches",
    )
    plot_cmd.add_argument(
        "--selection",
        default=None,
        help="sélection (ex. sample10-seed45) ; défaut : la plus récente",
    )
    plot_cmd.add_argument(
        "--prompt-versions",
        action="append",
        metavar="V1,V2",
        help="versions attendues pour la couverture (défaut : v1,v2,v3,v4)",
    )
    plot_cmd.set_defaults(func=cmd_plot)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f"erreur : {error}") from error
    except OmniRouteError as error:
        raise SystemExit(f"erreur OmniRoute : {error}") from error


if __name__ == "__main__":
    main()
