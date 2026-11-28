# Post-correction OCR — HIPE-OCRepair 2026

Moteur unique pour tester des modèles sur ICDAR2017 français, avec une règle
simple : **réglage sur `train`, score final une seule fois sur `test`**.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-notebooks.txt   # matplotlib pour les graphes
```

`requirements.txt` installe le scorer officiel en editable. Le moteur
retombe aussi sur `HIPE-OCRepair-scorer/` s'il est présent dans le dépôt.

## Structure

```
ocr_repair/            moteur (client, prompts, méthodes, scores, CLI)
notebooks/             pages de lecture et de comparaison
results/tuning/global_summary.csv   tous les runs de réglage
results/tuning/runs/<run_id>/       résumé du run courant
results/tuning/latest_run.json      pointeur vers le dernier run
results/final/                      scores finaux, non écrasables
runs/                               postcorrections + manifestes + traces
cache/omniroute/                    réponses du modèle, indexées par prompt
HIPE-OCRepair-2026-data/   données sources, jamais modifiées
```

## Les trois splits

| split | documents | ground truth | usage |
|---|---:|---|---|
| `train` | 391 | oui | réglage des prompts, comparaison des modèles |
| `test` | 100 | oui | score final, **une seule fois** |
| `masked-test` | 100 | non | sortie de soumission |

Le fichier `masked-test` ne peut pas être scoré : le CLI refuse.

## Commandes

### Échantillon rapide

Pour un test de tuyauterie sur 3 documents tirés au hasard :

```bash
python -m ocr_repair tune --split train --sample 3 --seed 42 \
  --models ministral-3:3b \
  --methods baseline,approche-a,approche-b
```

`--sample` et `--limit` sont exclusifs ; `--limit N` prend les N premiers
documents, `--sample N` en tire N au hasard. La sélection (`mode`, `seed`,
`document_ids`) est enregistrée dans les résultats et les manifestes, donc un
tirage est reproductible.

Pour scorer une sortie partielle produite avec `predict --sample` :

```bash
python -m ocr_repair score \
  --reference <fichier de référence complet> \
  --hypothesis <sortie partielle> \
  --partial
```

`--partial` restreint la référence aux documents présents dans l'hypothèse et
refuse d'être combiné à `--final`. Une soumission `masked-test` ne peut pas être
échantillonnée : elle doit couvrir tous les documents.

### Modèles de raisonnement

`--no-think` envoie `reasoning_effort: "none"` au endpoint. C'est le réglage
qui désactive effectivement le raisonnement de Qwen3.5 via OmniRoute/Ollama.

`--max-tokens` vaut **4096 par défaut** et sert de plafond unique pour tous
les appels : repérage, proposition, vérification et approche A. Le CLI échoue
explicitement si une réponse est tronquée (`finish_reason: "length"`), au lieu
de scorer un texte coupé.

```bash
python -m ocr_repair tune --split train --sample 3 --seed 45 \
  --model ollama/qwen3.5:9b-q4_K_M --method approche-a --no-think
```

Si un provider utilise un autre mécanisme, passe-le via `--extra-body`, par
exemple pour vLLM :

```bash
--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'
```

### Comparer des modèles sur train

```bash
python -m ocr_repair tune \
  --split train \
  --models ministral-3:3b,qwen2.5:7b \
  --methods baseline,approche-a,approche-b \
  --endpoint http://localhost:11434/v1
```

Les méthodes disponibles sont `baseline`, `approche-a` et `approche-b`.
Les anciens noms `direct` et `staged` ne sont plus acceptés.

| méthode | appels par document | rôle |
|---|---:|---|
| `baseline` | 0 | OCR brut recopié tel quel, mesure « avant correction » |
| `approche-a` | 1 | correction directe en une passe |
| `approche-b` | 3 | repérage, proposition, vérification, puis application |

`approche-b` n'applique une correction que si elle est acceptée à l'étape de
vérification, différente de l'original et présente exactement une fois dans le
texte. Ce garde-fou est plus strict que la seule sortie du modèle : il évite
les réécritures et les remplacements ambigus. La trace enregistre la
couverture des trois étapes (détectés, proposés, vérifiés, appliqués, ignorés).
Si le repérage ne renvoie aucun candidat, les étapes 2 et 3 sont sautées ; si
aucune proposition n'est retenue, la vérification est sautée aussi.

Chaque couple `(modèle, méthode)` produit :

- `results/tuning/<modele>__<methode>__<hash>__<selection>.json` — scores complets + cMER par document
- `runs/tuning/<modele>__<methode>__<hash>__<selection>/predictions.jsonl` — sorties
- `runs/tuning/<modele>__<methode>__<hash>__<selection>/traces.json` — détections, propositions, refus
- `results/tuning/runs/<run_id>/summary.csv` — résumé du run courant
- `results/tuning/global_summary.csv` — tous les runs, dédupliqués

Le hash est celui des prompts (`prompt_digest`) : deux versions de consignes
coexistent dans le réglage au lieu de s'écraser.

La baseline « aucune correction » est toujours calculée avec le même chemin de
score, donc la comparaison est honnête.

### Inspecter les résultats

```bash
jupyter lab notebooks/
```

- `01_baseline.ipynb` : baseline OCR brut sur `test`, sans appel API
- `02_comparer_modeles.ipynb` : deux graphes, dernier run et global
- `03_resultats_finaux.ipynb` : lit `results/final/*.json`, ne calcule rien

### Graphes

```bash
python -m ocr_repair plot --scope latest
python -m ocr_repair plot --scope global
```

Sorties : `results/plots/latest.png` et `results/plots/global.png`. Le graphe
global sépare les échantillons (`sample3-seed45`, `all391`, …) : on ne compare
jamais deux selections différentes dans le même panneau.

### Produire une sortie de test

```bash
python -m ocr_repair predict \
  --split test --final \
  --tag final-ministral-approche-a \
  --model ministral-3:3b --method approche-a
```

`--final` est obligatoire : c'est la confirmation que les prompts sont figés.
Sortie : `runs/final-ministral-approche-a/predictions/....jsonl` + `manifest.json`
(modèle, endpoint, hash des prompts, SHA-256 de la référence et des sorties).

### Scorer une sortie de test

```bash
python -m ocr_repair score \
  --reference HIPE-OCRepair-2026-data/data/v0.9/icdar2017/fr/hipe-ocrepair-bench_v0.9_icdar2017_v1.1_test_fr.jsonl \
  --hypothesis runs/final-ministral-approche-a/predictions/hipe-ocrepair-bench_v0.9_icdar2017_v1.1_test_fr__ministral-3-3b__approche-a.jsonl \
  --final
```

Le score final est écrit dans `results/final/`. S'il existe déjà, le CLI refuse
de l'écraser sans `--force`. Un fichier final incomplet est refusé, ainsi qu'un
fichier mélangeant plusieurs systèmes ou versions de prompts.

### Soumission

```bash
python -m ocr_repair predict \
  --split masked-test --final \
  --team mon-equipe --run run1 \
  --model ministral-3:3b --method approche-a \
  --tag soumission-run1
```

Sortie :
`runs/soumission-run1/predictions/mon-equipe_hipe-ocrepair-bench_v0.9_icdar2017_v1.1_masked-test_fr_run1.jsonl`.

Règles de nommage : team name en minuscules, alphanumérique et tirets, sans
underscore ; `run1` à `run3` ; un modèle et une méthode par soumission.

## Normalisation et méthode

Toutes les mesures passent par
`Evaluation(...).score_over_datasets(normalize=True)`. Le scorer normalise la
référence et chaque hypothèse avec la même fonction : minuscules, ponctuation
remplacée par des espaces, espaces compactés, accents conservés (`é` ≠ `e`).
La baseline OCR brut est une hypothèse comme une autre, donc traitée pareil.
Aucune normalisation maison n'est appliquée en amont.

Les prompts sont versionnés dans `ocr_repair/prompts.py`. Leur empreinte
(`prompt_digest`) est enregistrée dans chaque manifeste et chaque fichier de
résultat. Modifier un prompt invalide aussi les entrées de cache concernées.

## Cache

Chaque réponse est mise en cache dans `cache/omniroute/`, indexée par
`(endpoint, modèle, prompt système, texte, mode JSON, température)`. Relancer
un run ne repaie que les documents ou prompts nouveaux. `--no-cache` désactive
le cache.

Variables d'environnement : `OMNIROUTE_BASE_URL`, `OMNIROUTE_API_KEY`,
`HIPE_DATA_ROOT` (racine des données, par défaut
`HIPE-OCRepair-2026-data/data/v0.9`).

## Pièges connus

- Le `schema/hipe-ocrepair.schema.json` du dépôt de données a un `required`
  mal placé. Le scorer embarque une version corrigée : valide avec
  `hipe-ocrepair-scorer` plutôt qu'avec ce fichier.
- Ne score jamais `train` comme si c'était une évaluation finale.
- Ne touche pas aux prompts après le premier `score --final` : sinon le hash
  enregistré ne correspond plus au système évalué.
