"""Méthodes de post-correction : baseline, approche A, approche B."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .omniroute import OmniRouteClient, clean_response, parse_json_list
from .prompts import DEFAULT_PROMPT_VERSION, get_prompt

METHODS = ("baseline", "approche-a", "approche-b")


@dataclass
class Outcome:
    text: str
    trace: dict[str, Any] = field(default_factory=dict)


def baseline(text: str) -> Outcome:
    """Aucune correction : le texte OCR brut."""
    return Outcome(text=text, trace={"method": "baseline"})


def approche_a(
    text: str,
    *,
    client: OmniRouteClient,
    model: str,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> Outcome:
    """Approche A : une seule passe, le modèle renvoie le texte corrigé."""
    raw = client.chat(
        model=model,
        system=get_prompt(prompt_version, "approche-a"),
        user=text,
    )
    return Outcome(
        text=clean_response(raw),
        trace={"method": "approche-a", "prompt_version": prompt_version},
    )


def apply_verified(
    text: str, verified: list[Any]
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Applique des corrections vérifiées, sans jamais deviner.

    Une correction n'est appliquée que si elle est acceptée (`apply is True`),
    non identique à l'original et présente exactement une fois dans le texte.
    Ce garde-fou d'application est plus strict que l'étape 3 du modèle : il
    évite qu'une correction acceptée mais ambiguë réécrive le document.
    """
    corrected = text
    applied: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for candidate in verified:
        if not isinstance(candidate, dict):
            skipped.append({"candidat": candidate, "raison": "format invalide"})
            continue

        original = candidate.get("original")
        replacement = candidate.get("correction")

        if not isinstance(original, str) or not isinstance(replacement, str) or not original:
            skipped.append({**candidate, "raison": "original/correction invalide"})
            continue
        if candidate.get("apply") is not True:
            skipped.append({**candidate, "raison": "refusé par la vérification"})
            continue
        if original == replacement:
            skipped.append({**candidate, "raison": "correction identique"})
            continue

        occurrences = corrected.count(original)
        if occurrences == 0:
            skipped.append({**candidate, "raison": "occurrence absente"})
            continue
        if occurrences > 1:
            skipped.append({**candidate, "raison": "occurrence ambiguë"})
            continue

        corrected = corrected.replace(original, replacement, 1)
        applied.append(candidate)

    return corrected, applied, skipped


def _originals(items: list[Any]) -> list[str]:
    return [
        item["original"]
        for item in items
        if isinstance(item, dict) and isinstance(item.get("original"), str)
    ]


def approche_b(
    text: str,
    *,
    client: OmniRouteClient,
    model: str,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> Outcome:
    """Approche B : repérage -> proposition -> vérification -> application.

    La trace expose la couverture des trois étapes pour vérifier que chaque
    candidat détecté a bien reçu une proposition, puis une vérification.
    """
    detected = parse_json_list(
        client.chat(
            model=model,
            system=get_prompt(prompt_version, "detect"),
            user=text,
        ),
        keys=("candidats", "candidates", "segments"),
    )
    empty_coverage = {
        "detectes": 0,
        "proposes": 0,
        "verifies": 0,
        "appliques": 0,
        "ignores": 0,
        "sans_proposition": [],
        "hors_detection": [],
    }
    if not detected:
        return Outcome(
            text=text,
            trace={
                "method": "approche-b",
                "prompt_version": prompt_version,
                "detected": [],
                "proposed": [],
                "verified": [],
                "applied": [],
                "skipped": [],
                "couverture": empty_coverage,
                "sortie_anticipee": "aucun_candidat",
            },
        )

    proposed = parse_json_list(
        client.chat(
            model=model,
            system=get_prompt(prompt_version, "propose"),
            user=json.dumps(
                {"texte": text, "candidats": detected}, ensure_ascii=False
            ),
        ),
        keys=("propositions", "proposals", "corrections"),
    )
    if not proposed:
        detected_originals = _originals(detected)
        return Outcome(
            text=text,
            trace={
                "method": "approche-b",
                "prompt_version": prompt_version,
                "detected": detected,
                "proposed": [],
                "verified": [],
                "applied": [],
                "skipped": [],
                "couverture": {
                    **empty_coverage,
                    "detectes": len(detected),
                    "sans_proposition": detected_originals,
                },
                "sortie_anticipee": "aucune_proposition",
            },
        )

    verified = parse_json_list(
        client.chat(
            model=model,
            system=get_prompt(prompt_version, "verify"),
            user=json.dumps(
                {"texte": text, "propositions": proposed}, ensure_ascii=False
            ),
        ),
        keys=("verifications", "vérifications", "results"),
    )

    corrected, applied, skipped = apply_verified(text, verified)

    detected_originals = _originals(detected)
    proposed_originals = _originals(proposed)
    couverture = {
        "detectes": len(detected),
        "proposes": len(proposed),
        "verifies": len(verified),
        "appliques": len(applied),
        "ignores": len(skipped),
        "sans_proposition": [
            original
            for original in detected_originals
            if original not in proposed_originals
        ],
        "hors_detection": [
            original
            for original in proposed_originals
            if original not in detected_originals
        ],
    }

    trace = {
        "method": "approche-b",
        "prompt_version": prompt_version,
        "detected": detected,
        "proposed": proposed,
        "verified": verified,
        "applied": applied,
        "skipped": skipped,
        "couverture": couverture,
    }
    return Outcome(text=corrected, trace=trace)


def run_method(
    method: str,
    text: str,
    *,
    client: OmniRouteClient | None = None,
    model: str | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> Outcome:
    """Point d'entrée unique, utilisé par le CLI et les notebooks."""
    if method == "baseline":
        return baseline(text)
    if method not in METHODS:
        raise ValueError(
            f"méthode inconnue: {method!r} (attendu: {', '.join(METHODS)})"
        )
    if client is None or model is None:
        raise ValueError(f"la méthode {method!r} exige un client et un modèle")
    if method == "approche-a":
        return approche_a(
            text, client=client, model=model, prompt_version=prompt_version
        )
    return approche_b(text, client=client, model=model, prompt_version=prompt_version)
