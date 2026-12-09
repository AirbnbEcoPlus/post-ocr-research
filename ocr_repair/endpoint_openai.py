"""Client unique pour tout endpoint OpenAI-compatible (Ollama, vLLM, etc.)."""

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
# Un `model_cooldown` fournisseur a été observé à 44 s : un plafond à 30 s ne
# pouvait pas l'absorber.
RETRY_MAX_SLEEP = 60
DEFAULT_RETRIES = 3


def _load_env_file() -> None:
    """Charge `PROJECT_ROOT/.env` sans écraser l'environnement déjà défini."""
    path = PROJECT_ROOT / ".env"
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


_load_env_file()


class OpenAIEndpointError(RuntimeError):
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
    raise OpenAIEndpointError(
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
        raise OpenAIEndpointError(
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

    raise OpenAIEndpointError(f"aucun JSON exploitable dans la réponse : {text[:400]!r}")


def _next_object_start(body: str, start: int) -> int | None:
    """Prochain `{` qui commence vraisemblablement un objet de la liste.

    Après un objet invalide, on veut repartir au suivant sans se laisser piéger
    par un `{` présent dans une valeur texte (un `reason` avec des guillemets
    cassés, par exemple). Deux indices : le `{` suit une virgule, un crochet ou
    le début, et il est immédiatement suivi d'une clé JSON, donc d'un `"`.
    """
    index = start
    length = len(body)
    while index < length:
        if body[index] == "{":
            previous = index - 1
            while previous >= 0 and body[previous] in " \t\r\n":
                previous -= 1
            follows_separator = previous < 0 or body[previous] in ",[]}"
            after = index + 1
            while after < length and body[after] in " \t\r\n":
                after += 1
            if follows_separator and after < length and body[after] == '"':
                return index
        index += 1
    return None


def salvage_json_list(text: str) -> tuple[list[Any], int]:
    """Récupère les objets complets d'un tableau JSON invalide.

    Renvoie `(objets, nb_objets_perdus)`. Deux cas produisent un objet perdu :
    - la réponse est coupée et le dernier objet est incomplet ;
    - un objet est syntaxiquement invalide (guillemets non échappés, virgule en
      trop, accolade mal placée).

    Dans les deux cas on repart sur l'objet suivant au lieu de tout jeter : une
    seule valeur cassée ne doit pas emporter les suivantes. Les objets acceptés
    sont toujours décodés par `raw_decode`, donc entiers.
    """
    cleaned = clean_response(text)
    start = cleaned.find("[")
    if start < 0:
        return [], 0
    body = cleaned[start + 1 :]
    decoder = json.JSONDecoder()
    items: list[Any] = []
    index = 0
    length = len(body)
    dropped = 0
    while index < length:
        while index < length and body[index] in " \t\r\n,":
            index += 1
        if index >= length or body[index] == "]":
            break
        try:
            value, end = decoder.raw_decode(body, index)
        except json.JSONDecodeError:
            dropped += 1
            # On repart après l'objet cassé, pas après `error.pos` : pour une
            # virgule parasite, l'erreur peut tomber dans l'objet *suivant*,
            # et on sauterait alors son `{`.
            resume = _next_object_start(body, index + 1)
            if resume is None:
                break
            index = resume
            continue
        items.append(value)
        index = end
    # Une reprise après un objet cassé peut tomber sur un fragment de chaîne
    # (`"correction"`, une valeur orpheline). Dès qu'il y a au moins un objet,
    # on ne garde que les objets : les tableaux de chaînes restent intacts,
    # mais les débris d'un objet mal formé ne deviennent pas des candidats.
    if any(isinstance(item, dict) for item in items):
        items = [item for item in items if isinstance(item, dict)]
    return items, dropped


def parse_json_list(text: str, keys: tuple[str, ...] = ()) -> list[Any]:
    """Parse une réponse qui doit être un tableau JSON.

    Accepte aussi un objet englobant (`{"candidats": [...]}`) ou un objet
    unique de type candidat. Un tableau tronqué est une erreur : on ne doit
    jamais récupérer un objet interne et le faire passer pour la liste
    complète. `parse_json_list_lossy` garde, lui, les objets intacts d'un
    tableau coupé, en signalant combien d'objets ont été perdus.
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
    raise OpenAIEndpointError(
        "tableau JSON attendu, reçu "
        f"{type(value).__name__} : "
        f"{json.dumps(value, ensure_ascii=False)[:400]!r}"
    )


def parse_json_list_lossy(
    text: str, keys: tuple[str, ...] = ()
) -> tuple[list[Any], int]:
    """Comme `parse_json_list`, mais ne lève jamais sur une réponse illisible.

    Trois cas ne sont pas fatals : une réponse coupée par `max_tokens`, un
    objet syntaxiquement invalide (guillemets non échappés, virgule en trop), et
    une réponse sans aucun objet exploitable. Les objets entiers restent
    exploitables, et le garde-fou d'application (`apply_verified`) ne se fie
    qu'à des objets entiers. Le nombre d'objets perdus est renvoyé pour que la
    trace le dise.

    Une réponse entièrement illisible renvoie `([], 1)` : l'étape est traitée
    comme « rien trouvé », le texte reste intact, et la trace signale la perte.
    Une coupure entre deux objets (dernière virgule, sans objet entamé) renvoie
    aussi `1` : la réponse est incomplète même si aucun objet n'est perdu.
    """
    try:
        return parse_json_list(text, keys), 0
    except (OpenAIEndpointError, json.JSONDecodeError):
        items, dropped = salvage_json_list(text)
        if not items:
            # Aucun objet exploitable : ne rien fabriquer. Pour l'approche B,
            # cela équivaut à « aucun candidat », donc aucun texte abîmé.
            return [], 1
        return items, max(dropped, 1)


@dataclass
class OpenAIEndpointClient:
    """Appels `/chat/completions` avec retries et cache disque.

    Le cache est indexé par (endpoint, modèle, prompt système, texte, mode JSON,
    température, max_tokens, no_think, extra_body) : modifier un réglage
    invalide automatiquement les entrées concernées.
    """

    base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_ENDPOINT_BASE_URL")
        or DEFAULT_BASE_URL
    )
    api_key: str | None = field(
        default_factory=lambda: os.getenv("OPENAI_ENDPOINT_API_KEY")
    )
    timeout: int = 300
    retries: int = DEFAULT_RETRIES
    cache_dir: Path | None = PROJECT_ROOT / "cache" / "endpoint-openai"
    temperature: float = 0.0
    max_tokens: int | None = DEFAULT_MAX_TOKENS
    no_think: bool = False
    extra_body: dict[str, Any] = field(default_factory=dict)
    # Compteurs d'attente, remis à zéro par le CLI avant chaque document.
    waits: dict[str, int] = field(default_factory=dict)

    def _rester(self, code: int, attempt: int) -> None:
        """Attente exponentielle avant un nouvel essai, plafonnée à 60 s."""
        if code == 429:
            self.waits["429"] = self.waits.get("429", 0) + 1
        time.sleep(min(2**attempt, RETRY_MAX_SLEEP))

    def chat(
        self,
        *,
        model: str,
        system: str,
        user: str,
        json_mode: bool = False,
        max_tokens: int | None = None,
        allow_truncated: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> str:
        """Un appel, et le contenu tel que le modèle l'a rendu.

        Une réponse coupée par `max_tokens` ou vide n'est plus une erreur : elle
        est renvoyée telle quelle, et `meta` (si fourni) reçoit `finish_reason`,
        `truncated`, `empty` et `cached`. Le score décide ensuite, pas le
        client.

        `allow_truncated` est conservé pour les appelants existants : il ne
        change plus rien, puisque rien n'est levé.
        """
        effective_max_tokens = (
            max_tokens if max_tokens is not None else self.max_tokens
        )
        key = self._cache_key(
            model, system, user, json_mode, effective_max_tokens
        )
        if self.cache_dir is not None:
            cached = self._read_cache(key)
            if cached is not None:
                content, finish_reason = cached
                self._fill_meta(meta, content, finish_reason, cached=True)
                return content

        content, finish_reason = self._request(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            json_mode=json_mode,
            max_tokens=effective_max_tokens,
            allow_truncated=allow_truncated,
        )
        # Une réponse vide est probablement un incident de provider : on ne la
        # met pas en cache, pour qu'un nouvel essai puisse la remplacer.
        if self.cache_dir is not None and content.strip():
            self._write_cache(key, model, content, finish_reason)
        self._fill_meta(meta, content, finish_reason, cached=False)
        return content

    @staticmethod
    def _fill_meta(
        meta: dict[str, Any] | None,
        content: str,
        finish_reason: str | None,
        *,
        cached: bool,
    ) -> None:
        if meta is None:
            return
        meta.update(
            {
                "finish_reason": finish_reason,
                "truncated": finish_reason == "length",
                "empty": not content.strip(),
                "cached": cached,
            }
        )

    def chat_messages(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        json_mode: bool = False,
        max_tokens: int | None = None,
        allow_truncated: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> str:
        """Appel avec un historique complet de messages.

        Utilisé par la stratégie `conversation` (v4) : le modèle voit ses
        réponses précédentes. La clé de cache porte sur la liste complète,
        donc un historique différent est un appel différent.
        `chat()` garde son ancien format de clé : le cache existant reste
        valide.

        Comme `chat`, une réponse vide ou coupée est renvoyée telle quelle et
        décrite dans `meta`.
        """
        effective_max_tokens = (
            max_tokens if max_tokens is not None else self.max_tokens
        )
        key = self._cache_key_messages(
            model, messages, json_mode, effective_max_tokens
        )
        if self.cache_dir is not None:
            cached = self._read_cache(key)
            if cached is not None:
                content, finish_reason = cached
                self._fill_meta(meta, content, finish_reason, cached=True)
                return content

        content, finish_reason = self._request(
            model=model,
            messages=messages,
            json_mode=json_mode,
            max_tokens=effective_max_tokens,
            allow_truncated=allow_truncated,
        )
        if self.cache_dir is not None and content.strip():
            self._write_cache(key, model, content, finish_reason)
        self._fill_meta(meta, content, finish_reason, cached=False)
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

    def _cache_key_messages(
        self,
        model: str,
        messages: list[dict[str, str]],
        json_mode: bool,
        max_tokens: int | None,
    ) -> str:
        payload = json.dumps(
            [
                self.base_url,
                model,
                messages,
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

    def _read_cache(self, key: str) -> tuple[str, str | None] | None:
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return str(payload["response"]), payload.get("finish_reason")
        except (KeyError, json.JSONDecodeError, TypeError, OSError):
            return None

    def _write_cache(
        self,
        key: str,
        model: str,
        response: str,
        finish_reason: str | None = None,
    ) -> None:
        assert self.cache_dir is not None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_path(key)
        payload = {
            "model": model,
            "response": response,
            "finish_reason": finish_reason,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def _request(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        json_mode: bool,
        max_tokens: int | None,
        allow_truncated: bool = False,
    ) -> tuple[str, str | None]:
        """Requête HTTP, et couple `(contenu, finish_reason)`.

        Le contenu est renvoyé tel quel : une réponse coupée ou vide n'est pas
        une erreur ici. Seuls les échecs de transport et les réponses d'enveloppe
        invalides lèvent.
        """
        payload: dict[str, Any] = dict(self.extra_body)
        payload.update(
            {
                "model": model,
                "temperature": self.temperature,
                "messages": messages,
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
                finish_reason = (
                    choices[0].get("finish_reason")
                    if isinstance(choices, list)
                    and choices
                    and isinstance(choices[0], dict)
                    else None
                )
                # Une réponse coupée n'est plus une erreur : le contenu
                # partiel est renvoyé, et le scorer le jugera.
                break
            except HTTPError as error:
                if error.code in RETRY_STATUS and attempt < attempts:
                    self._rester(error.code, attempt)
                    continue
                detail = ""
                try:
                    body = error.read(500).decode("utf-8", "replace").strip()
                    if body:
                        detail = f" — {body}"
                except Exception:
                    pass
                raise OpenAIEndpointError(
                    f"HTTP {error.code} sur {url}: {error.reason}{detail}"
                ) from error
            except (URLError, TimeoutError, OSError) as error:
                if attempt < attempts:
                    self._rester(0, attempt)
                    continue
                raise OpenAIEndpointError(f"appel impossible vers {url}: {error}") from error
        else:  # pragma: no cover - la boucle lève toujours avant
            raise OpenAIEndpointError(f"appel impossible vers {url}")

        return self._extract_content(result), finish_reason

    @staticmethod
    def _extract_content(result: Any) -> str:
        try:
            message = result["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise OpenAIEndpointError(f"réponse inattendue: {result!r}") from error
        if not isinstance(message, dict):
            raise OpenAIEndpointError(f"message de réponse inattendu: {message!r}")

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

        # Contenu absent, uniquement du reasoning, ou type inattendu : on
        # renvoie une chaîne vide. Le modèle n'a rien rendu d'exploitable, et
        # c'est au scorer de le dire, pas au client de l'inventer.
        return ""
