"""Lecture, écriture et conventions de nommage HIPE-OCRepair."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(
    os.getenv("HIPE_DATA_ROOT")
    or PROJECT_ROOT / "HIPE-OCRepair-2026-data" / "data" / "v0.9"
)

SPLITS = ("train", "test", "masked-test")
TEAM_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
RUN_RE = re.compile(r"^run[1-3]$")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Charge un JSONL en ignorant les lignes vides."""
    path = Path(path)
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _atomic_write(path: Path, content: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)


def save_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    """Écrit un JSONL de façon atomique (pas de fichier à moitié rempli)."""
    lines = [json.dumps(record, ensure_ascii=False) + "\n" for record in records]
    _atomic_write(path, "".join(lines))


def save_json(path: Path, data: Any) -> None:
    """Écrit un JSON lisible de façon atomique."""
    _atomic_write(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def document_id(record: dict[str, Any]) -> str:
    try:
        return record["document_metadata"]["document_id"]
    except (KeyError, TypeError) as error:
        raise ValueError("enregistrement sans document_metadata.document_id") from error


def with_output(record: dict[str, Any], text: str, system: str) -> dict[str, Any]:
    """Copie l'enregistrement de référence et remplit uniquement la sortie.

    On ne reconstruit jamais un enregistrement réduit : `document_metadata`,
    `ocr_hypothesis` et `ground_truth` restent intacts.
    """
    output = copy.deepcopy(record)
    output["ocr_postcorrection_output"] = {
        "transcription_unit": text,
        "ocr_postcorrection_system": system,
    }
    return output


def with_baseline(record: dict[str, Any]) -> dict[str, Any]:
    """Sortie « aucune correction » : le texte OCR brut."""
    text = record["ocr_hypothesis"]["transcription_unit"]
    return with_output(record, text, "baseline-ocr")


def dataset_dir(
    dataset: str, language: str = "fr", data_root: Path | None = None
) -> Path:
    return Path(data_root or DEFAULT_DATA_ROOT) / dataset / language


def find_reference(
    dataset: str,
    split: str,
    language: str = "fr",
    data_root: Path | None = None,
) -> Path:
    """Trouve le fichier de référence exact pour un dataset/split/langue.

    Le suffixe est comparé littéralement, donc `test` ne confond pas
    `..._test_fr.jsonl` avec `..._masked-test_fr.jsonl`.
    """
    if split not in SPLITS:
        raise ValueError(f"split inconnu: {split!r} (attendu: {', '.join(SPLITS)})")
    directory = dataset_dir(dataset, language, data_root)
    matches = sorted(directory.glob(f"*_{split}_{language}.jsonl"))
    if not matches:
        raise FileNotFoundError(
            f"aucun fichier *_{split}_{language}.jsonl dans {directory}"
        )
    if len(matches) > 1:
        raise ValueError(
            f"plusieurs fichiers pour {dataset}/{split}/{language}: "
            + ", ".join(path.name for path in matches)
        )
    return matches[0]


def slugify_model(model: str) -> str:
    """Rend un identifiant de modèle utilisable dans un nom de fichier."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-")
    return slug.lower() or "model"


def submission_name(reference_path: Path, team: str, run: str) -> str:
    """Nom officiel de soumission : `<team>_<stem>_runN.jsonl`."""
    if not TEAM_RE.match(team):
        raise ValueError(
            "team name invalide: minuscules alphanumériques et tirets uniquement, "
            "sans underscore"
        )
    if not RUN_RE.match(run):
        raise ValueError("run invalide: run1, run2 ou run3")
    return f"{team}_{Path(reference_path).stem}_{run}.jsonl"


def is_masked(reference: list[dict[str, Any]]) -> bool:
    """Vrai si aucun enregistrement ne contient de ground truth exploitable."""
    if not reference:
        raise ValueError("fichier de référence vide")
    return all(
        not (record.get("ground_truth") or {}).get("transcription_unit")
        for record in reference
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
