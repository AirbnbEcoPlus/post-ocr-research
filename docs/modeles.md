# Modèles — utilisés, utilisables, catalogue complet

État au **11 novembre 2026**. Source des identifiants : endpoint OmniRoute
`https://router.endide.com/v1/models` et fichiers de résultats du dépôt
(`results/tuning/global_summary.csv`).

Un identifiant de modèle est **exact** : c'est la chaîne complète à passer à
`--model`. Un préfixe de provider change le routage, pas seulement l'affichage.
`openrouter/qwen/qwen3.5-9b` et `ollama/qwen3.5:9b` sont deux modèles différents
du point de vue du client.

---

## 1. Modèles utilisés dans les benchmarks

Tous les runs ci-dessous portent sur `train`, sélection `sample10-seed45`
(10 documents, graine 45), prompts `v1` (`6679e86abd1c`), température 0,
`--no-think`. Ce sont des runs de **réglage**, pas des scores finaux : avec
10 documents, les intervalles de confiance sont très larges.

### Résultats

| ID exact | Modèle | Params | Méthode | Génération | Docs | cMER micro | cMER macro | wMER micro | Statut |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| `openrouter/mistralai/ministral-8b-2512` | Ministral 3 8B 2512 | 8B | approche-a | nothink, 64k | 10 | **0.1002** | **0.0948** | **0.1939** | réglage |
| `openrouter/mistralai/ministral-8b-2512` | Ministral 3 8B 2512 | 8B | approche-b | nothink, 64k | 10 | 0.0446 | 0.0462 | 0.1579 | réglage |
| `openrouter/mistralai/ministral-3b-2512` | Ministral 3 3B 2512 | 3B | approche-a | nothink, 64k | 10 | 0.0488 | 0.0512 | 0.1471 | réglage |
| `openrouter/mistralai/ministral-3b-2512` | Ministral 3 3B 2512 | 3B | approche-b | nothink, 64k | 0 | — | — | — | échec (JSON tronqué) |
| `openrouter/google/gemma-3-12b-it` | Gemma 3 12B IT | 12B | approche-a | nothink, 64k | 10 | 0.0379 | 0.0391 | 0.1352 | réglage |
| `openrouter/google/gemma-3-12b-it` | Gemma 3 12B IT | 12B | approche-b | nothink, 64k | 0 | — | — | — | échec (HTTP 429) |
| `openrouter/qwen/qwen3.5-9b` | Qwen3.5 9B | 9B | approche-a | nothink, 4096 | 10 | 0.0299 | 0.0316 | 0.1169 | réglage |
| `openrouter/qwen/qwen3.5-9b` | Qwen3.5 9B | 9B | approche-b | nothink, 4096 | 0 | — | — | — | échec (tronqué) |
| `openrouter/qwen/qwen3.5-9b` | Qwen3.5 9B | 9B | approche-b | nothink, 8000 | 10 | 0.0374 | 0.0393 | 0.1348 | réglage |
| `ollama/qwen3.5:4b-mlx` | Qwen3.5 4B (MLX) | 4B | approche-a | nothink, 64k | 10 | 0.0364 | 0.0381 | 0.1359 | réglage |
| `ollama/qwen3.5:4b-mlx` | Qwen3.5 4B (MLX) | 4B | approche-b | nothink, 64k | 10 | 0.0402 | 0.0412 | 0.1486 | réglage |
| `ollama/gemma4:12b-mlx` | Gemma 4 12B (MLX) | 12B | approche-a | nothink, 64k | 10 | 0.0358 | 0.0370 | 0.1277 | réglage |
| `ollama/gemma4:12b-mlx` | Gemma 4 12B (MLX) | 12B | approche-b | nothink, 64k | 10 | 0.0357 | 0.0370 | 0.1301 | réglage |
| `baseline` | OCR brut, aucune correction | — | baseline | — | 10 | 0.0390 | 0.0399 | 0.1412 | référence |

Lecture rapide :

- Seul **Ministral 3 8B 2512 en approche-a** se détache nettement de la
  baseline sur cet échantillon (cMER micro 0.1002 contre 0.0390), mais son
  intervalle haut est à 0.2146 : c'est un signal, pas une preuve.
- Plusieurs modèles font **moins bien que la baseline** en cMER micro
  (Gemma 3 12B, Qwen3.5 9B en 4096, Gemma 4). Autrement dit : ils corrigent du
  texte déjà correct ou introduisent des erreurs.
- `approche-b` (3 appels) n'est pas automatiquement meilleure
  qu'`approche-a` : sur Ministral 8B elle divise le score par deux.
- Un échec n'est pas toujours un mauvais modèle : Gemma 3 12B a échoué en
  approche-b sur un **429 rate limit** (`model_cooldown`), Ministral 3B sur un
  **JSON tronqué**, Qwen3.5 9B sur `finish_reason: length` à 4096 tokens. Le
  rerun à 8000 tokens est passé.

### Détail des échecs

| Modèle | Méthode | Erreur exacte |
|---|---|---|
| `openrouter/google/gemma-3-12b-it` | approche-b | `HTTP 429 — All credentials for model google/gemma-3-12b-it are cooling down` (`reset_seconds: 44`) |
| `openrouter/mistralai/ministral-3b-2512` | approche-b | `tableau JSON incomplet ou invalide, probablement tronqué` |
| `openrouter/qwen/qwen3.5-9b` | approche-b | `réponse tronquée : max_tokens atteint avant la fin de la correction` à 4096 |

---

## 2. Modèles utilisables

### 2.1 Ollama local, via OmniRoute (`ollama/…`)

Ces modèles sont exposés par l'endpoint avec le préfixe `ollama/`. Le même
modèle existe souvent en double sous `ollama-local/…` ; les deux routent vers
la même instance Ollama.

| ID exact | Nom catalogue | Contexte | Benchmarké |
|---|---|---:|---|
| `ollama/gemma4:12b-mlx` | Gemma4:12b Mlx | 128k | oui |
| `ollama/qwen3.5:4b-mlx` | Qwen3.5:4b Mlx | 128k | oui |
| `ollama/qwen3.5:4b` | Qwen3.5:4b | 128k | non |
| `ollama/qwen3.5:9b` | Qwen3.5:9b | 128k | non |
| `ollama/qwen3.5:9b-q4_K_M` | Qwen3.5:9b Q4_K_M | 128k | non |
| `ollama/ministral-3:8b` | Ministral 3:8B | 128k | non |
| `ollama/ministral-3:3b` | Ministral 3:3B | 128k | non |
| `ollama/aya-expanse:8b` | Aya Expanse:8b | 128k | non |
| `ollama/embeddinggemma-2:740m` | embedding | — | non (embedding) |
| `ollama/embeddinggemma-2:latest` | embedding | — | non (embedding) |
| `ollama/embeddinggemma` | embedding | 128k | non (embedding) |
| `ollama/nomic-embed-text` | embedding | 128k | non (embedding) |
| `ollama/bge-m3` | embedding | 128k | non (embedding) |

Les variantes `-mlx` sont des builds Apple Silicon : elles ne tournent que sur
la machine qui héberge l'instance Ollama, pas sur le cluster.

### 2.2 OpenRouter, via OmniRoute (`openrouter/…`)

Le catalogue `openrouter` expose 1 280 identifiants. Les quatre utilisés en
benchmark :

| ID exact | Nom catalogue | Contexte | Benchmarké |
|---|---|---:|---|
| `openrouter/mistralai/ministral-3b-2512` | Mistral: Ministral 3 3B 2512 | 131k | oui |
| `openrouter/mistralai/ministral-8b-2512` | Mistral: Ministral 3 8B 2512 | 262k | oui |
| `openrouter/google/gemma-3-12b-it` | Google: Gemma 3 12B | 131k | oui |
| `openrouter/qwen/qwen3.5-9b` | Qwen: Qwen3.5-9B | 262k | oui |

### 2.3 vLLM auto-hébergé (Morgoth)

Le serveur du dépôt (`slurm/serve_vllm.sbatch`) sert un seul modèle :

| ID exact (`--model`) | Modèle HuggingFace | Contexte |
|---|---|---:|
| `qwen3.5-9b` | `Qwen/Qwen3.5-9B` | 8192 (`--max-model-len`) |

Ici l'identifiant est le `--served-model-name` du job, **pas** le nom
HuggingFace. `--model Qwen/Qwen3.5-9B` renvoie `404 model not found`. Voir
`docs/slurm-vllm.md`.

### 2.4 Combos et auto-routage

Le catalogue contient aussi des pseudo-modèles `auto/*` (owned_by `combo`) qui
choisissent un modèle derrière :

```text
auto/best-coding        auto/best-reasoning     auto/best-fast
auto/best-vision        auto/best-chat          auto/best-coding-fast
auto/pro-coding         auto/pro-reasoning
```

À éviter en benchmark : le modèle réel change entre deux appels, donc le run
n'est pas reproductible même avec température 0.

---

## 3. Catalogue complet OmniRoute

Le fichier **`docs/modeles-omniroute.csv`** contient les **7 269 identifiants
exacts** renvoyés par `GET /v1/models`, avec provider, type, nom lisible,
contexte, tokens de sortie max, modalités et capacités.

Colonnes : `id,provider,kind,name,context_length,max_output_tokens,input_modalities,output_modalities,tool_calling,reasoning,thinking`.

Répartition par type : 6 975 chat, 188 image, 85 embedding, 21 vidéo.

| Provider (`owned_by`) | Identifiants |
|---|---:|
| `literouter` | 1 933 |
| `command-code` | 1 296 |
| `openrouter` | 1 280 |
| `nous-research` | 864 |
| `orcarouter` | 357 |
| `github` | 210 |
| `openadapter` | 200 |
| `aihorde` | 167 |
| `modelscope` | 142 |
| `devin-cli-agentic` | 127 |
| `nvidia` | 112 |
| `ollama-cloud` | 70 |
| `opencode-go` | 66 |
| `gemini` | 61 |
| `mistral` | 57 |
| `codex-app-server` | 52 |
| `combo` | 51 |
| `auggie` | 28 |
| `ollama-local` | 26 |
| `logfare` | 23 |
| `agy` | 20 |
| `cloudflare-playground` | 20 |
| `deepseek` | 20 |
| `cloudflare-ai` | 19 |
| `baseten` | 16 |
| `zai` | 14 |
| `zcode` | 14 |
| `agnes` | 13 |
| `duckduckgo-web` | 6 |
| `veoaifree-web` | 4 |
| `uncloseai` | 1 |

Régénérer le fichier :

```bash
curl -s -H "Authorization: Bearer ${OMNIROUTE_API_KEY:-sk-…}" \
  "${OMNIROUTE_BASE_URL:-https://router.endide.com/v1}/models" -o /tmp/models.json
python - <<'PY'
import csv, json
src = json.load(open("/tmp/models.json"))["data"]
cols = ["id", "provider", "kind", "name", "context_length",
        "max_output_tokens", "input_modalities", "output_modalities",
        "tool_calling", "reasoning", "thinking"]
def kind(m):
    mid = m["id"].lower()
    if "embed" in mid or "rerank" in mid:
        return "embedding"
    out = m.get("output_modalities") or []
    for media in ("image", "video", "audio"):
        if media in out:
            return media
    return "chat"
with open("docs/modeles-omniroute.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for m in sorted(src, key=lambda m: (m.get("owned_by", ""), m["id"])):
        caps = m.get("capabilities") or {}
        w.writerow({
            "id": m["id"],
            "provider": m.get("owned_by", ""),
            "kind": kind(m),
            "name": m.get("name", ""),
            "context_length": m.get("context_length", ""),
            "max_output_tokens": m.get("max_output_tokens", ""),
            "input_modalities": ",".join(m.get("input_modalities") or []),
            "output_modalities": ",".join(m.get("output_modalities") or []),
            "tool_calling": caps.get("tool_calling", ""),
            "reasoning": caps.get("reasoning", ""),
            "thinking": caps.get("thinking", caps.get("supportsThinking", "")),
        })
PY
```

Vérifier qu'un identifiant existe avant de lancer un run :

```bash
grep -i 'ministral' docs/modeles-omniroute.csv
```

### Limites du catalogue

- **Présence ≠ disponibilité.** Un identifiant listé peut renvoyer un 429
  (`model_cooldown`) ou une erreur d'authentification selon le provider.
- Les providers agrégateurs (`literouter`, `command-code`, `orcarouter`,
  `openadapter`, `aihorde`, `duckduckgo-web`, `veoaifree-web`) revendent ou
  relaient des modèles d'autres fournisseurs. Le même modèle peut apparaître
  sous plusieurs identifiants avec des quotas et des prix différents.
- Les entrées `:batch`, `-none`, `-low`, `-medium`, `-high`, `-max` sont des
  variantes de tarif ou de budget de raisonnement, pas des modèles distincts.
- Le catalogue ne dit rien de la qualité en post-correction OCR. Un modèle
  classé « reasoning » ou « coder » n'est pas meilleur pour recopier du texte
  bruité : il a tendance à réécrire.

---

## 4. Ajouter un modèle au benchmark

```bash
python -m ocr_repair tune \
  --split train --sample 10 --seed 45 \
  --model 'ollama/ministral-3:8b' \
  --method approche-a,approche-b \
  --no-think --max-tokens 64000
```

Plusieurs modèles d'un coup :

```bash
--models 'ollama/ministral-3:3b,ollama/ministral-3:8b,openrouter/mistralai/ministral-8b-2512'
```

Le cache est indexé par modèle : changer d'identifiant rappelle réellement le
modèle, même si les poids sont identiques derrière.
