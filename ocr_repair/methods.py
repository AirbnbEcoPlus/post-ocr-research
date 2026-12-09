"""Méthodes de post-correction : baseline, approche A, approche B."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .endpoint_openai import (
    OpenAIEndpointClient,
    clean_response,
    parse_json_list,
    parse_json_list_lossy,
)
from .prompts import (
    DEFAULT_PROMPT_VERSION,
    covers,
    get_prompt,
    rappel,
    strategy,
)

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
    client: OpenAIEndpointClient,
    model: str,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> Outcome:
    """Approche A : une seule passe, le modèle renvoie le texte corrigé."""
    if not covers(prompt_version, "approche-a"):
        raise ValueError(
            f"la version {prompt_version!r} ne couvre pas l'approche A "
            "(versions A : v1, v2, v3)"
        )
    meta: dict[str, Any] = {}
    raw = client.chat(
        model=model,
        system=get_prompt(prompt_version, "approche-a"),
        user=text,
        meta=meta,
    )
    trace: dict[str, Any] = {
        "method": "approche-a",
        "prompt_version": prompt_version,
    }
    # Une réponse vide ou coupée est conservée telle quelle : c'est la sortie du
    # modèle, le scorer la jugera. On la signale seulement dans la trace.
    if meta.get("truncated") or meta.get("empty"):
        trace["troncatures"] = {"approche-a": 1}
    if meta.get("finish_reason"):
        trace["finish_reason"] = meta["finish_reason"]
    if meta.get("empty"):
        trace["reponse_vide"] = True
    return Outcome(text=clean_response(raw), trace=trace)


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


def normalize_detected(items: list[Any]) -> list[Any]:
    """Ramène une détection à des objets `{"original": ...}`.

    Certains modèles renvoient `["mot1", "mot2"]` au lieu de
    `[{"original": "mot1"}]`. Sans normalisation, la liste est acceptée par le
    parseur mais aucun candidat n'est exploité (`_originals` ignore les
    chaînes) : le document sort inchangé et le run paraît mauvais sans erreur.
    """
    normalized: list[Any] = []
    for item in items:
        if isinstance(item, str):
            if item:
                normalized.append({"original": item})
        else:
            normalized.append(item)
    return normalized


def _detect_payload(version: str, text: str) -> str:
    """Message de repérage : texte brut, avec le rappel s'il existe.

    v1 et v2 n'ont pas de rappel : le message reste exactement le texte, comme
    avant, donc le cache et les runs v1 restent valides.
    """
    instructions = rappel(version, "detect")
    if not instructions:
        return text
    return f"{instructions}\n\nTexte :\n{text}"


def _user_payload(version: str, stage: str, payload: dict[str, Any]) -> str:
    """Payload JSON d'une étape, avec le rappel de la version s'il existe."""
    instructions = rappel(version, stage)
    if instructions:
        payload = {"instructions": instructions, **payload}
    return json.dumps(payload, ensure_ascii=False)


# Le prompt demande « 30 segments maximum ». Le plafond est une défense contre
# un modèle qui part en boucle (105 fragments sur un document en v4) : au-delà
# de 200, la réponse est de toute façon illisible. Il est assez haut pour ne
# jamais modifier un run déjà mesuré (le plus gros observé en v1 : 73).
MAX_CANDIDATS = 200


def _troncatures(**compteurs: int) -> dict[str, int]:
    """Compteurs d'objets perdus (réponse coupée) ou écartés (plafond)."""
    return {name: int(value) for name, value in compteurs.items() if value}


def _plafonner(candidats: list[Any], limite: int = MAX_CANDIDATS) -> list[Any]:
    """Garde les `limite` premiers candidats."""
    return candidats[:limite]


def approche_b(
    text: str,
    *,
    client: OpenAIEndpointClient,
    model: str,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> Outcome:
    """Approche B : repérage -> proposition -> vérification -> application.

    Trois stratégies selon la version :
    - `stateless`    : chaque étape reçoit le texte et la sortie précédente ;
    - `cumulatif`    : `verify` reçoit en plus les candidats détectés ;
    - `conversation` : une seule conversation, le modèle voit ses réponses.

    La trace expose la couverture des trois étapes pour vérifier que chaque
    candidat détecté a bien reçu une proposition, puis une vérification.
    """
    mode = strategy(prompt_version)
    if mode == "conversation":
        return _approche_b_conversation(
            text, client=client, model=model, prompt_version=prompt_version
        )

    detect_raw, detect_perdus = parse_json_list_lossy(
        client.chat(
            model=model,
            system=get_prompt(prompt_version, "detect"),
            user=_detect_payload(prompt_version, text),
            allow_truncated=True,
        ),
        keys=("candidats", "candidates", "segments"),
    )
    detected_bruts = normalize_detected(detect_raw)
    detected = _plafonner(detected_bruts)
    empty_coverage = {
        "detectes": 0,
        "proposes": 0,
        "verifies": 0,
        "appliques": 0,
        "ignores": 0,
        "sans_proposition": [],
        "hors_detection": [],
    }
    base_trace = {
        "method": "approche-b",
        "prompt_version": prompt_version,
        "strategie": mode,
        "troncatures": _troncatures(candidats_coupes=detect_perdus, ignores=len(detected_bruts) - len(detected)),
    }
    if not detected:
        return Outcome(
            text=text,
            trace={
                **base_trace,
                "detected": [],
                "proposed": [],
                "verified": [],
                "applied": [],
                "skipped": [],
                "couverture": empty_coverage,
                "sortie_anticipee": "aucun_candidat",
            },
        )

    propose_raw, propose_perdus = parse_json_list_lossy(
        client.chat(
            model=model,
            system=get_prompt(prompt_version, "propose"),
            user=_user_payload(
                prompt_version,
                "propose",
                {"texte": text, "candidats": detected},
            ),
            allow_truncated=True,
        ),
        keys=("propositions", "proposals", "corrections"),
    )
    proposed = _plafonner(propose_raw)
    if propose_perdus:
        base_trace["troncatures"]["propose"] = propose_perdus
    if not proposed:
        detected_originals = _originals(detected)
        return Outcome(
            text=text,
            trace={
                **base_trace,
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

    verify_payload: dict[str, Any] = {"texte": text, "propositions": proposed}
    if mode == "cumulatif":
        verify_payload["candidats"] = detected
    verify_raw, verify_perdus = parse_json_list_lossy(
        client.chat(
            model=model,
            system=get_prompt(prompt_version, "verify"),
            user=_user_payload(prompt_version, "verify", verify_payload),
            allow_truncated=True,
        ),
        keys=("verifications", "vérifications", "results"),
    )
    if verify_perdus:
        base_trace["troncatures"]["verify"] = verify_perdus
    verified = _plafonner(verify_raw)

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
        **base_trace,
        "verify_contexte": "detect+propose" if mode == "cumulatif" else "propose",
        "detected": detected,
        "proposed": proposed,
        "verified": verified,
        "applied": applied,
        "skipped": skipped,
        "couverture": couverture,
    }
    return Outcome(text=corrected, trace=trace)


def _approche_b_conversation(
    text: str,
    *,
    client: OpenAIEndpointClient,
    model: str,
    prompt_version: str,
) -> Outcome:
    """Approche B en une seule conversation (v4).

    Le texte n'est envoyé qu'une fois, au tour de repérage. Les tours suivants
    ne portent que la consigne : le modèle a ses réponses dans l'historique.
    Les garde-fous d'application restent identiques (`apply_verified`).
    """
    messages: list[dict[str, str]] = [
        {"role": "system", "content": get_prompt(prompt_version, "approche-b-system")},
        {
            "role": "user",
            "content": f"{get_prompt(prompt_version, 'detect')}\n\nTexte :\n{text}",
        },
    ]
    raw = client.chat_messages(
        model=model, messages=messages, allow_truncated=True
    )
    messages.append({"role": "assistant", "content": raw})
    detect_raw, detect_perdus = parse_json_list_lossy(
        raw, keys=("candidats", "candidates", "segments")
    )
    detected_bruts = normalize_detected(detect_raw)
    detected = _plafonner(detected_bruts)

    base_trace = {
        "method": "approche-b",
        "prompt_version": prompt_version,
        "strategie": "conversation",
        "tours": 1,
        "troncatures": _troncatures(
            candidats_coupes=detect_perdus,
            ignores=len(detected_bruts) - len(detected),
        ),
        "detected": detected,
        "proposed": [],
        "verified": [],
        "applied": [],
        "skipped": [],
        "couverture": {
            "detectes": len(detected),
            "proposes": 0,
            "verifies": 0,
            "appliques": 0,
            "ignores": 0,
            "sans_proposition": [],
            "hors_detection": [],
        },
    }
    if not detected:
        return Outcome(text=text, trace={**base_trace, "sortie_anticipee": "aucun_candidat"})

    messages.append({"role": "user", "content": get_prompt(prompt_version, "propose")})
    raw = client.chat_messages(
        model=model, messages=messages, allow_truncated=True
    )
    messages.append({"role": "assistant", "content": raw})
    propose_raw, propose_perdus = parse_json_list_lossy(
        raw, keys=("propositions", "proposals", "corrections")
    )
    proposed = _plafonner(propose_raw)
    if propose_perdus:
        base_trace["troncatures"]["propose"] = propose_perdus
    base_trace["tours"] = 2
    base_trace["proposed"] = proposed
    if not proposed:
        return Outcome(
            text=text,
            trace={
                **base_trace,
                "couverture": {
                    **base_trace["couverture"],
                    "sans_proposition": _originals(detected),
                },
                "sortie_anticipee": "aucune_proposition",
            },
        )

    messages.append({"role": "user", "content": get_prompt(prompt_version, "verify")})
    raw = client.chat_messages(
        model=model, messages=messages, allow_truncated=True
    )
    messages.append({"role": "assistant", "content": raw})
    verify_raw, verify_perdus = parse_json_list_lossy(
        raw, keys=("verifications", "vérifications", "results")
    )
    if verify_perdus:
        base_trace["troncatures"]["verify"] = verify_perdus
    verified = _plafonner(verify_raw)

    corrected, applied, skipped = apply_verified(text, verified)

    detected_originals = _originals(detected)
    proposed_originals = _originals(proposed)
    base_trace["tours"] = 3
    base_trace["verified"] = verified
    base_trace["applied"] = applied
    base_trace["skipped"] = skipped
    base_trace["couverture"] = {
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
    return Outcome(text=corrected, trace=base_trace)


def run_method(
    method: str,
    text: str,
    *,
    client: OpenAIEndpointClient | None = None,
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
        if not covers(prompt_version, "approche-a"):
            raise ValueError(
                f"la version {prompt_version!r} ne couvre pas l'approche A "
                "(versions A : v1, v2, v3)"
            )
        return approche_a(
            text, client=client, model=model, prompt_version=prompt_version
        )
    return approche_b(text, client=client, model=model, prompt_version=prompt_version)
