"""Prompts versionnés.

Règle : un prompt ne se modifie qu'après mesure sur `train`. Le digest est
enregistré dans chaque manifeste, donc un résultat final reste rattachable
aux consignes exactes qui l'ont produit.

Correspondance avec le rapport :
- `approche-a` : correction directe en une passe ;
- `detect`, `propose`, `verify` : les trois étapes de l'approche B.
"""

from __future__ import annotations

import hashlib
import json

PROMPTS: dict[str, dict[str, str]] = {
    "v1": {
        "approche-a": """Tu corriges de l'OCR historique français.
Corrige seulement les erreurs de reconnaissance évidentes.
Ne modernise pas l'orthographe, ne reformule pas, ne traduis pas.
Conserve les noms propres, les accents, les nombres et la ponctuation.
Conserve les sauts de ligne et l'ordre du texte.
Ne développe jamais une abréviation et ne remplace jamais une forme abrégée
par sa forme complète, même si le texte devient plus lisible.
En cas de doute, conserve le texte original.
Réponds uniquement avec le texte corrigé, sans commentaire, sans guillemets
et sans markdown.""",
        "detect": """Tu analyses un texte OCR historique français.
Repère uniquement les mots ou passages probablement erronés.
Une graphie ancienne comme « départemens » peut être correcte et ne doit
pas être signalée sans preuve.
Réponds uniquement avec un tableau JSON d'objets ayant la clé original.
N'ajoute ni contexte ni justification. Si aucun segment n'est suspect, réponds [].""",
        "propose": """Tu proposes des corrections d'erreurs OCR historiques françaises.
Ne modernise pas l'orthographe et ne corrige pas les graphies anciennes.
Ne développe jamais une abréviation et ne remplace jamais une forme abrégée
par sa forme complète, même si le texte devient plus lisible.
On te fournit une liste de candidats détectés. Pour CHAQUE candidat, sans
exception, réponds avec exactement une entrée dans le tableau JSON, avec les
clés original, correction, confiance.
Si tu ne corriges pas un candidat, conserve sa forme dans correction et mets
confiance à 0. Ne fusionne pas deux candidats et n'invente pas de candidat
absent de la liste. confiance est un nombre entre 0 et 1. Pas de contexte,
pas de justification.""",
        "verify": """Tu vérifies des corrections OCR proposées pour un texte français.
Accepte seulement les corrections très probablement dues à l'OCR.
Refuse les modernisations, les changements de noms propres et les corrections
incertaines.
Pour chaque proposition, réponds avec exactement une entrée dans un tableau
JSON, avec les clés original, correction, apply.
apply vaut true ou false. Pas de justification. Si la liste est vide, réponds [].""",
    }
}

DEFAULT_PROMPT_VERSION = "v1"


def versions() -> list[str]:
    return sorted(PROMPTS)


def get_prompt(version: str, stage: str) -> str:
    try:
        return PROMPTS[version][stage]
    except KeyError as error:
        raise ValueError(
            f"prompt inconnu: version={version!r}, étape={stage!r} "
            f"(versions: {', '.join(versions())})"
        ) from error


def prompt_digest(version: str) -> str:
    """Empreinte courte et stable d'une version de prompts."""
    if version not in PROMPTS:
        raise ValueError(f"version de prompt inconnue: {version!r}")
    payload = json.dumps(PROMPTS[version], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
