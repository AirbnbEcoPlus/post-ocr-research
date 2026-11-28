"""Client unique pour tout endpoint OpenAI-compatible (OmniRoute, Ollama, vLLM…)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .io import PROJECT_ROOT

DEFAULT_BASE_URL = "https://router.endide.com/v1"
DEFAULT_MAX_TOKENS = 4096
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
DEFAULT_API_KEY = "sk-8d3191f514550309-e9b0f2-d3b9491b"


class OmniRouteError(RuntimeError):
    """Erreur de transport, de réponse ou de parsing JSON."""


def clean_response(text: str) -> str:
    """Retire les fences markdown parasites autour d'une réponse texte."""
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            text = "\n".join(lines[1:-1]).strip()
    return text


def parse_json(text: str) -> Any:
    """Extrait le premier objet ou tableau JSON d'une réponse de modèle.

    Tolère les fences markdown et le bavardage avant/après le JSON.
    """
    text = clean_response(text)
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
            return value
        except json.JSONDecodeError:
            continue
    raise OmniRouteError(
        f"le modèle n'a pas renvoyé de JSON exploitable: {text[:300]!r}"
    )


COMMON_LIST_KEYS = (
    "candidats",
    "candidates",
    "propositions",
    "proposals",
    "verifications",
    "vérifications",
    "results",
    "items",
    "data",
    "segments",
)


def _find_json_value(text: str) -> Any:
    """Cherche une valeur JSON complète, en préférant les tableaux."""
    decoder = json.JSONDecoder()
    incomplete_array = False
    for index, char in enumerate(text):
        if char != "[":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
            return value
        except json.JSONDecodeError:
            incomplete_array = True

    if incomplete_array:
        raise OmniRouteError(
            "tableau JSON incomplet ou invalide, probablement tronqué : "
            f"{text[:400]!r}"
        )

    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
            return value
        except json.JSONDecodeError:
            continue

    raise OmniRouteError(f"aucun JSON exploitable dans la réponse : {text[:400]!r}")


def parse_json_list(text: str, keys: tuple[str, ...] = ()) -> list[Any]:
    """Parse une réponse qui doit être un tableau JSON.

    Accepte aussi un objet englobant (`{"candidats": [...]}`) ou un objet
    unique de type candidat. En revanche, un tableau tronqué est une erreur :
    on ne doit jamais récupérer un objet interne et le faire passer pour la
    liste complète.
    """
    cleaned = clean_response(text)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        value = _find_json_value(cleaned)

    if isinstance(value, list):
        return value
    if value is None:
        return []
    if isinstance(value, dict):
        for key in (*keys, *COMMON_LIST_KEYS):
            item = value.get(key)
            if isinstance(item, list):
                return item
        if "original" in value or "correction" in value:
            return [value]
        list_values = [item for item in value.values() if isinstance(item, list)]
        if len(list_values) == 1:
            return list_values[0]
    raise OmniRouteError(
        "tableau JSON attendu, reçu "
        f"{type(value).__name__} : "
        f"{json.dumps(value, ensure_ascii=False)[:400]!r}"
    )


@dataclass
class OmniRouteClient:
    """Appels `/chat/completions` avec retries et cache disque.

    Le cache est indexé par (endpoint, modèle, prompt système, texte, mode JSON,
    température, max_tokens, no_think, extra_body) : modifier un réglage
    invalide automatiquement les entrées concernées.
    """

    base_url: str = field(
        default_factory=lambda: os.getenv("OMNIROUTE_BASE_URL") or DEFAULT_BASE_URL
    )
    api_key: str | None = field(
        default_factory=lambda: os.getenv("OMNIROUTE_API_KEY") or DEFAULT_API_KEY
    )
    timeout: int = 300
    retries: int = 3
    cache_dir: Path | None = PROJECT_ROOT / "cache" / "omniroute"
    temperature: float = 0.0
    max_tokens: int | None = DEFAULT_MAX_TOKENS
    no_think: bool = False
    extra_body: dict[str, Any] = field(default_factory=dict)

    def chat(
        self,
        *,
        model: str,
        system: str,
        user: str,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> str:
        effective_max_tokens = (
            max_tokens if max_tokens is not None else self.max_tokens
        )
        key = self._cache_key(
            model, system, user, json_mode, effective_max_tokens
        )
        if self.cache_dir is not None:
            cached = self._read_cache(key)
            if cached is not None:
                return cached

        content = self._request(
            model=model,
            system=system,
            user=user,
            json_mode=json_mode,
            max_tokens=effective_max_tokens,
        )
        if self.cache_dir is not None:
            self._write_cache(key, model, content)
        return content

    # ------------------------------------------------------------------
    # interne
    # ------------------------------------------------------------------

    def _cache_key(
        self,
        model: str,
        system: str,
        user: str,
        json_mode: bool,
        max_tokens: int | None,
    ) -> str:
        payload = json.dumps(
            [
                self.base_url,
                model,
                system,
                user,
                json_mode,
                self.temperature,
                max_tokens,
                self.no_think,
                self.extra_body,
            ],
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / f"{key}.json"

    def _read_cache(self, key: str) -> str | None:
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))["response"]
        except (KeyError, json.JSONDecodeError, TypeError, OSError):
            return None

    def _write_cache(self, key: str, model: str, response: str) -> None:
        assert self.cache_dir is not None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_path(key)
        payload = {
            "model": model,
            "response": response,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def _request(
        self,
        *,
        model: str,
        system: str,
        user: str,
        json_mode: bool,
        max_tokens: int | None,
    ) -> str:
        payload: dict[str, Any] = dict(self.extra_body)
        payload.update(
            {
                "model": model,
                "temperature": self.temperature,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
        )
        if self.no_think and "reasoning_effort" not in payload:
            payload["reasoning_effort"] = "none"
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = self.base_url.rstrip("/") + "/chat/completions"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        attempts = max(1, self.retries)

        for attempt in range(1, attempts + 1):
            request = Request(url, data=data, headers=headers, method="POST")
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    result = json.load(response)
                choices = result.get("choices") if isinstance(result, dict) else None
                if (
                    isinstance(choices, list)
                    and choices
                    and isinstance(choices[0], dict)
                    and choices[0].get("finish_reason") == "length"
                ):
                    raise OmniRouteError(
                        "réponse tronquée : max_tokens atteint avant la fin "
                        "de la correction"
                    )
                break
            except HTTPError as error:
                if error.code in RETRY_STATUS and attempt < attempts:
                    time.sleep(min(2**attempt, 30))
                    continue
                detail = ""
                try:
                    body = error.read(500).decode("utf-8", "replace").strip()
                    if body:
                        detail = f" — {body}"
                except Exception:
                    pass
                raise OmniRouteError(
                    f"HTTP {error.code} sur {url}: {error.reason}{detail}"
                ) from error
            except (URLError, TimeoutError, OSError) as error:
                if attempt < attempts:
                    time.sleep(min(2**attempt, 30))
                    continue
                raise OmniRouteError(f"appel impossible vers {url}: {error}") from error
        else:  # pragma: no cover - la boucle lève toujours avant
            raise OmniRouteError(f"appel impossible vers {url}")

        content = self._extract_content(result)
        if not content.strip():
            raise OmniRouteError("le modèle a renvoyé une réponse vide")
        return content

    @staticmethod
    def _extract_content(result: Any) -> str:
        try:
            message = result["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise OmniRouteError(f"réponse inattendue: {result!r}") from error
        if not isinstance(message, dict):
            raise OmniRouteError(f"message de réponse inattendu: {message!r}")

        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content
        # Certains endpoints renvoient une liste de blocs de texte.
        if isinstance(content, list):
            text = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
            )
            if text.strip():
                return text

        reasoning = message.get("reasoning_content") or message.get("reasoning")
        if reasoning:
            excerpt = str(reasoning)[:200].replace("\n", " ")
            raise OmniRouteError(
                "le modèle a renvoyé uniquement du reasoning, avec un contenu "
                f"final vide : {excerpt!r}"
            )
        raise OmniRouteError(f"contenu de réponse inattendu: {content!r}")
