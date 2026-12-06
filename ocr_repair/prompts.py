"""Prompts versionnés.

Règle : un prompt ne se modifie qu'après mesure sur `train`. Le digest est
enregistré dans chaque manifeste, donc un résultat final reste rattachable
aux consignes exactes qui l'ont produit.

Correspondance avec le rapport :
- `approche-a` : correction directe en une passe ;
- `detect`, `propose`, `verify` : les trois étapes de l'approche B.

Versions de l'approche A : v1, v2, v3.
Versions de l'approche B : v1, v2, v3, v4.

Chaque version est un instantané complet : toutes les étapes qu'elle couvre y
figurent, même quand une seule a changé. Un run est ainsi rattachable à un jeu
de consignes cohérent, et non à un mélange de versions.

Chaque version porte aussi une stratégie interne (clé `_strategie`) et des
rappels injectés dans le message utilisateur (clé `_rappels`). Ces clés
entrent dans le digest : changer une stratégie invalide automatiquement les
entrées de cache concernées.

Stratégies de l'approche B :
- `stateless`     : chaque étape reçoit texte + la sortie de la précédente ;
- `cumulatif`     : `verify` reçoit en plus la liste des candidats détectés ;
- `conversation`  : une seule conversation, le modèle voit ses réponses.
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
    },
    "v2": {
        # La règle de forme de v3, sans le reste : c'est elle qui empêche la
        # réécriture du contexte. « Un mot à la fois » seul (version
        # précédente) donnait au modèle licence de réécrire autour du mot.
        "approche-a": """Tu corriges de l'OCR historique français.
Corrige seulement les erreurs de reconnaissance évidentes.
Une correction garde la première et la dernière lettre du mot et sa longueur
à un caractère près. Le reste du texte est recopié à l'identique.
Ne modernise pas l'orthographe, ne reformule pas, ne traduis pas.
Conserve les noms propres, les accents, les nombres et la ponctuation.
Conserve les sauts de ligne et l'ordre du texte.
Ne développe jamais une abréviation, même si le texte devient plus lisible.
En cas de doute, conserve le texte original.
Réponds uniquement avec le texte corrigé, sans commentaire, sans guillemets
et sans markdown.""",
        "detect": """Tu repères les erreurs d'OCR dans un texte historique français.
Un segment est UN SEUL MOT, sans exception : jamais deux mots, jamais un
groupe de mots, jamais un passage. Recopie ce mot exactement tel qu'il est
écrit, accentué et ponctué.
Signale un mot seulement si un indice interne le prouve : suite de caractères
impossible, glyphes confondus (rn/m, l/I/1, cl/d, ri/n, 0/O), lettre doublée
ou manquante, chiffre au milieu d'un mot.
Ne signale jamais une graphie ancienne, un mot rare plausible, un nom propre
inconnu, une abréviation, ni un mot coupé par un trait d'union.
Sortie : un tableau JSON d'objets à clé unique original, dans l'ordre du
texte, sans doublon, au plus 30, les plus sûrs d'abord.
Si rien n'est suspect, réponds exactement [].""",
        "propose": """Tu proposes des corrections d'OCR pour un texte historique français.
On te donne le texte et une liste de candidats détectés.
Règles :
- corrige uniquement une erreur de reconnaissance ; ne modernise pas
  l'orthographe et ne touche pas aux graphies anciennes ;
- ne développe jamais une abréviation ;
- ne remplace pas un mot par un synonyme, ne reformule pas ;
- la correction répare des caractères (glyphes confondus, lettre manquante ou
  doublée, mots collés ou scindés), elle ne réécrit pas la phrase.
Sortie : pour CHAQUE candidat, exactement une entrée, même ordre, clés
original, correction, confiance.
- si tu ne corriges pas un candidat, recopie son original dans correction et
  mets confiance à 0 ;
- confiance est un nombre entre 0 et 1, réservée aux corrections sûres ;
- ne fusionne pas deux candidats, n'en ajoute ni n'en retire aucun.
JSON compact, sans justification ni contexte, sans recopier le texte.""",
        "verify": """Tu vérifies des corrections d'OCR proposées pour un texte historique français.
Accepte une correction seulement si l'erreur s'explique par la reconnaissance :
glyphes confondus (rn/m, l/I/1, cl/d, ri/n, 0/O), lettre manquante ou doublée,
mots collés ou scindés.
Refuse si la proposition modernise l'orthographe ou une graphie ancienne,
modifie un nom propre sans preuve dans le texte, développe une abréviation,
remplace un mot par un synonyme, reformule, ou change plus que les caractères
fautifs.
Sortie : pour chaque proposition, exactement une entrée, même ordre, clés
original, correction, apply (true ou false). JSON compact, sans justification.
Si la liste est vide, réponds [].""",
        "_strategie": "stateless",
    },
    "v3": {
        # v2 + une contrainte sur les chiffres : la mesure sur 44_370 montre
        # que la réécriture restante porte sur des prix, fractions et dates
        # (« 71 1 » -> « 71 1/2 »). C'est le seul ajout de cette itération.
        "approche-a": """Tu corriges de l'OCR historique français.
Corrige seulement les erreurs de reconnaissance évidentes.
Une correction garde la première et la dernière lettre du mot et sa longueur
à un caractère près. Le reste du texte est recopié à l'identique.
Ne modifie jamais un chiffre, un nombre, un prix ni une date.
Ne modernise pas l'orthographe, ne reformule pas, ne traduis pas.
Conserve les noms propres, les accents, la ponctuation et les sauts de ligne.
Ne développe jamais une abréviation, même si le texte devient plus lisible.
En cas de doute, conserve le texte original.
Réponds uniquement avec le texte corrigé, sans commentaire, sans guillemets
et sans markdown.""",
        "detect": """Tu repères les erreurs d'OCR dans un texte historique français.
Un segment est UN SEUL MOT, sans exception : jamais deux mots, jamais un
groupe de mots, jamais un passage. Recopie ce mot exactement tel qu'il est
écrit, accentué et ponctué.
Une erreur peut sembler porter sur un groupe : traite toujours ses mots un par
un. « RIO-DE-JANEIRO, » se signale comme trois mots ; « en-son » comme deux
mots ; « M Buffet » comme deux mots. Ne rends jamais le groupe.
Signale un mot seulement si un indice le prouve : suite de caractères
impossible, glyphes confondus (rn/m, l/I/1, cl/d, ri/n, 0/O), lettre doublée
ou manquante, chiffre au milieu d'un mot, trait d'union ou ponctuation
parasite collé au mot.
Ne signale jamais une graphie ancienne, un mot rare plausible, ni un nom
propre reconnu tel quel.
Le texte contient toujours des erreurs : ne réponds [] que si vraiment aucun
mot ne présente d'indice.
Sortie : un tableau JSON d'objets à clé unique original, dans l'ordre du
texte, sans doublon, au plus 60, les plus sûrs d'abord.""",
        "propose": """Tu proposes des corrections d'OCR pour un texte historique français.
On te donne le texte et une liste de mots candidats.
Chaque candidat a été signalé parce qu'il contient une erreur : ton travail
est de la trouver.
Ta correction est un seul mot, le même, avec la même première et la même
dernière lettre et sa longueur à un caractère près. Un candidat se corrige
toujours dans ce cadre : relis-le lettre par lettre pour trouver la lettre
confondue, manquante ou en trop.
Ne modernise pas l'orthographe, ne développe jamais une abréviation, ne
remplace pas un mot par un synonyme, n'ajoute ni ne retire rien.
Sortie : pour CHAQUE candidat, exactement une entrée, même ordre, clés
original, correction, confiance. Ne fusionne pas deux candidats.
JSON compact, sans justification.""",
        "verify": """Tu vérifies des corrections d'OCR proposées pour un texte historique français.
On te donne le texte complet, les mots candidats et les propositions.
Mets apply à true seulement si la correction porte sur UN SEUL MOT, garde sa
première et sa dernière lettre, et change sa longueur d'un caractère au plus.
Mets apply à false dans tous les autres cas : correction de plusieurs mots,
ajout ou retrait d'un mot, changement de ponctuation, de chiffre ou de nom
propre, ou original absent des candidats.
Sortie : pour chaque proposition, exactement une entrée, même ordre, clés
original, correction, apply (true ou false). JSON compact, sans justification.""",
        "_strategie": "cumulatif",
        "_rappels": {
            "detect": """Rappel : un segment est UN MOT, copié exactement.
Jamais un groupe : découpe-le en mots. JSON [{"original": …}], 60 maximum.""",
            "propose": """Rappel : un seul mot, même première et même dernière lettre,
longueur à un caractère près. Un candidat se corrige toujours.""",
            "verify": """Rappel : un seul mot, extrémités intactes, longueur à un
caractère près, sinon apply false.""",
        },
    },
    "v4": {
        "approche-b-system": """Tu corriges de l'OCR historique français en trois tours, dans une seule
conversation. Tu vois tes réponses précédentes : garde-les cohérentes.
Tour 1 : repérer des mots, un mot par segment. Tour 2 : proposer une
correction par candidat. Tour 3 : vérifier et décider apply.
La limite de volume vaut à chaque tour : si un tour annonce un nombre de mots
signalés, ce nombre doit rester dans la limite indiquée. Ne recopie jamais le
texte dans tes réponses.
À chaque tour, réponds uniquement par le JSON demandé, sans commentaire ni
markdown. Les règles de fond ne changent pas : réparer la reconnaissance,
jamais moderniser, jamais développer une abréviation, jamais reformuler,
jamais toucher un nom propre sans preuve.""",
        "detect": """Tour 1 — repérage.
Un segment est UN SEUL MOT, sans exception. Une erreur qui semble porter sur
un groupe se découpe : « RIO-DE-JANEIRO, » est trois mots, « en-son » deux
mots. Ne rends jamais le groupe.
Signale un mot seulement si un indice le prouve : suite de caractères
impossible, glyphes confondus (rn/m, l/I/1, cl/d, ri/n, 0/O), lettre doublée
ou manquante, chiffre au milieu d'un mot, trait d'union ou ponctuation
parasite collé au mot.
Ne signale jamais une graphie ancienne, un mot rare plausible, ni un nom
propre reconnu tel quel.
Sortie : tableau JSON d'objets à clé unique original, copie exacte, dans
l'ordre du texte, au plus 40 mots. Vérifie ton compte avant de répondre et
garde les 40 plus sûrs. Si aucun mot ne présente d'indice, réponds [].""",
        "propose": """Tour 2 — proposition.
Pour CHAQUE mot que tu viens de repérer, donne exactement une entrée, même
ordre, clés original, correction, confiance.
Chaque candidat contient une erreur : ta correction est un seul mot, le même,
avec la même première et la même dernière lettre et sa longueur à un
caractère près. Relis chaque mot lettre par lettre pour trouver la lettre
confondue, manquante ou en trop.
Ne fusionne pas deux candidats, n'en ajoute ni n'en retire aucun.
JSON compact, sans justification, sans recopier le texte.""",
        "verify": """Tour 3 — vérification.
Pour chaque proposition, exactement une entrée, même ordre, clés original,
correction, apply (true ou false).
Mets apply à true si la correction porte sur UN SEUL MOT, garde sa première et
sa dernière lettre et change sa longueur d'un caractère au plus. C'est le
cadre d'une réparation d'OCR.
Mets apply à false si la correction sort de ce cadre : plusieurs mots, ajout
ou retrait d'un mot, changement de ponctuation, de chiffre ou de nom propre,
ou original que tu n'avais pas repéré.
JSON compact, sans justification.""",
        "_strategie": "conversation",
    },
}


DEFAULT_PROMPT_VERSION = "v1"


def versions() -> list[str]:
    return sorted(PROMPTS)


def has_stage(version: str, stage: str) -> bool:
    """Vrai si la version couvre cette étape (v4 ne couvre pas l'approche A)."""
    if version not in PROMPTS:
        raise ValueError(f"version de prompt inconnue: {version!r}")
    return stage in PROMPTS[version]


_B_METHOD_STAGES = ("detect", "propose", "verify")


def covers(version: str, method: str) -> bool:
    """Vrai si la version couvre une méthode du CLI.

    Une méthode B n'a pas de clé propre : elle est couverte quand ses trois
    étapes existent. C'est ce qui permet à v4 (qui n'a que
    `approche-b-system`, `detect`, `propose`, `verify`) de couvrir l'approche B
    sans couvrir l'approche A.
    """
    if version not in PROMPTS:
        raise ValueError(f"version de prompt inconnue: {version!r}")
    if method == "baseline":
        return True
    if method == "approche-a":
        return "approche-a" in PROMPTS[version]
    if method == "approche-b":
        return all(stage in PROMPTS[version] for stage in _B_METHOD_STAGES)
    raise ValueError(f"méthode inconnue: {method!r}")


def get_prompt(version: str, stage: str) -> str:
    try:
        return PROMPTS[version][stage]
    except KeyError as error:
        if version in PROMPTS:
            raise ValueError(
                f"l'étape {stage!r} n'existe pas dans la version {version!r} "
                f"(étapes: {', '.join(_stages(version))})"
            ) from error
        raise ValueError(
            f"prompt inconnu: version={version!r}, étape={stage!r} "
            f"(versions: {', '.join(versions())})"
        ) from error


def _stages(version: str) -> list[str]:
    return [key for key in PROMPTS[version] if not key.startswith("_")]


def strategy(version: str) -> str:
    """Stratégie de l'approche B pour cette version."""
    if version not in PROMPTS:
        raise ValueError(f"version de prompt inconnue: {version!r}")
    return PROMPTS[version].get("_strategie", "stateless")


def rappel(version: str, stage: str) -> str:
    """Rappel court injecté dans le message utilisateur (vide si absent)."""
    if version not in PROMPTS:
        raise ValueError(f"version de prompt inconnue: {version!r}")
    return PROMPTS[version].get("_rappels", {}).get(stage, "")


def prompt_digest(version: str) -> str:
    """Empreinte courte et stable d'une version de prompts."""
    if version not in PROMPTS:
        raise ValueError(f"version de prompt inconnue: {version!r}")
    payload = json.dumps(PROMPTS[version], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
