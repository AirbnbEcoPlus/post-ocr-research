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

### Parallélisme et limites de débit

Les documents sont indépendants : `--workers N` en traite plusieurs à la fois
(défaut **4**, `1` = séquentiel). À l'intérieur d'un document, les étages de
l'approche B restent en série (`detect` → `propose` → `verify`).

L'ordre des sorties ne dépend pas de l'ordre de complétion : un document arrivé
en retard reprend sa place dans `predictions.jsonl`, sinon le scoring serait
faussé.

Avec un endpoint mutualisé (OpenRouter), monter les workers augmente le risque
de `429 model_cooldown`. Le client réessaie avec une attente exponentielle
plafonnée à **60 s** (`--retries`, défaut 3) : un cooldown de 44 s observé sur
Gemma 3 12B est ainsi absorbé. Les attentes sont comptées par document dans la
trace (`attentes: {"429": n}`).

`max_tokens` n'affecte pas la vitesse de lecture du prompt mais la réservation
côté provider : inutile de monter à 64000, `12000` suffit largement pour une
passe de correction.

```bash
python -m ocr_repair tune --split train --sample 50 --seed 45 \
  --model openrouter/qwen/qwen3.5-9b \
  --methods approche-a --workers 4 --max-tokens 12000
```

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

### Versions de prompts

Les prompts sont versionnés dans `ocr_repair/prompts.py`. Chaque version est un
instantané complet : toutes les étapes qu'elle couvre y figurent, même quand
une seule a changé.

| version | approche A | approche B | stratégie B |
|---|:---:|:---:|---|
| `v1` | oui | oui | `stateless` |
| `v2` | oui | oui | `stateless` |
| `v3` | oui | oui | `cumulatif` |
| `v4` | non | oui | `conversation` |

- `stateless` : chaque étape reçoit le texte et la sortie de la précédente.
- `cumulatif` (v3) : `verify` reçoit en plus les candidats détectés
  (`texte` + `candidats` + `propositions`), les consignes étant à la fois en
  système et en rappel dans le message.
- `conversation` (v4) : une seule conversation (`approche-b-system` puis les
  consignes de tour) ; le modèle voit ses réponses, le texte n'est envoyé
  qu'au premier tour. `chat_messages` indexe le cache sur l'historique complet.

`v4` ne couvre pas l'approche A : un seul appel ne justifie pas un quatrième
jeu de consignes. Le CLI saute ce couple avec un message, et refuse
`predict --method approche-a --prompt-version v4`.

Comparer toutes les versions sur `train` :

```bash
python -m ocr_repair tune --split train --sample 10 --seed 45 \
  --model ministral-3:3b \
  --methods approche-a,approche-b \
  --prompt-versions v1,v2,v3,v4
```

Soit 7 runs : A en `v1/v2/v3`, B en `v1/v2/v3/v4`. `prompt_digest` distingue
aussi deux versions aux textes identiques mais aux stratégies différentes, donc
`v3-B` et `v4-B` ne se confondent ni dans les noms de fichiers ni dans
`global_summary.csv`. `predict` reste mono-version. `v1` reste la version par
défaut tant qu'une autre n'a pas gagné sur `train`.

`approche-b` n'applique une correction que si elle est acceptée à l'étape de
vérification, différente de l'original et présente exactement une fois dans le
texte. Ce garde-fou est plus strict que la seule sortie du modèle : il évite
les réécritures et les remplacements ambigus. La trace enregistre la
couverture des trois étapes (détectés, proposés, vérifiés, appliqués, ignorés).
Si le repérage ne renvoie aucun candidat, les étapes 2 et 3 sont sautées ; si
aucune proposition n'est retenue, la vérification est sautée aussi.

Chaque couple `(modèle, méthode, version)` produit :

- `results/tuning/<modele>__<methode>__<hash>__<selection>.json` — scores complets + cMER par document
- `runs/tuning/<modele>__<methode>__<hash>__<selection>/predictions.jsonl` — sorties
- `runs/tuning/<modele>__<methode>__<hash>__<selection>/traces.json` — détections, propositions, refus
- `results/tuning/runs/<run_id>/summary.csv` — résumé du run courant
- `results/tuning/global_summary.csv` — tous les runs, dédupliqués

Le hash est celui des prompts (`prompt_digest`) : deux versions de consignes
coexistent dans le réglage au lieu de s'écraser.

Les traces enregistrent aussi `strategie` (`stateless`, `cumulatif`,
`conversation`) et, pour v3, `verify_contexte: "detect+propose"`. Une détection
renvoyée sous forme de liste de chaînes (`["mot"]`) est normalisée en
`[{"original": "mot"}]` : sans cela le document sortait inchangé sans erreur.

La baseline « aucune correction » est toujours calculée avec le même chemin de
score, donc la comparaison est honnête.

### Inspecter les résultats

```bash
jupyter lab notebooks/
```

- `01_baseline.ipynb` : baseline OCR brut sur `test`, sans appel API
- `02_comparer_modeles.ipynb` : deux graphes, dernier run et global
- `03_resultats_finaux.ipynb` : les mêmes figures que `04`, appliquées aux
  scores finaux de `results/final/` (split `test`) : barres, progression,
  documents, appariement, métriques, chaîne B, refus, couverture. Plus le
  tableau du scorer, les réponses coupées et la traçabilité des manifestes.
  Ne calcule rien : lit.
- `04_comparer_approches.ipynb` : approches × versions de prompts pour un
  modèle donné (cMER par document, chaîne de l'approche B, couverture)

### Comparer les approches d'un modèle

Le modèle final est choisi ; on compare ensuite les approches et les versions
de prompts pour ce seul modèle :

```bash
python -m ocr_repair plot --scope approaches \
  --model openrouter/qwen/qwen3.5-9b \
  --selection sample10-seed45
```

Sorties dans `results/plots/approaches/` : barres approche × version,
progression vs `v1`, chaleur par document, appariement des documents, toutes
les métriques, chaîne de l'approche B, raisons de non-application, et matrice
de couverture. Un `index.json` liste les figures produites et celles sautées
faute de mesure. Le notebook `04_comparer_approches.ipynb` affiche les mêmes
figures.

Les figures n'affichent que le **nom court** du modèle (`qwen3.5-9b`), jamais
le préfixe de provider. Une version non mesurée est affichée `non mesuré` ou
sautée, jamais représentée par une barre à zéro.

### Réponses partielles : coupure, JSON invalide, plafond

Trois causes différentes produisent une trace partielle, et une seule est une
vraie coupure :

- **coupure** : le modèle atteint `--max-tokens` et le dernier objet est
  incomplet. L'approche A renvoie le texte partiel tel quel (le scorer le
  juge) ; l'approche B conserve les objets entiers.
- **objet JSON invalide** : guillemets non échappés dans une valeur, virgule en
  trop, accolade mal placée. Le parseur repart sur l'objet suivant au lieu de
  jeter la fin de la réponse : seul l'objet fautif est perdu.
- **plafond** : `detect` renvoie plus de 200 candidats ; le surplus est écarté
  et compté dans `ignores`. Ce n'est pas une coupure.

- pendant le run : `⚠ réponse incomplète (verify=1)` ;
- après le run : avertissement `ATTENTION ... sorties coupées sur N document(s)` ;
- dans le résultat : `troncatures` (par étage) et `documents_coupes` ;
- dans `global_summary.csv` : la colonne `documents_coupes`.

Un score calculé sur des réponses partielles reste un score de réglage :
augmente `--max-tokens` si la colonne n'est pas à zéro, et vérifie dans les
traces si la cause est bien une coupure et non un objet JSON invalide.

### Graphes

```bash
python -m ocr_repair plot --scope latest
python -m ocr_repair plot --scope global
```

Sorties : `results/plots/latest.png` et `results/plots/global.png`. Le graphe
global sépare les échantillons (`sample3-seed45`, `all391`, …) : on ne compare
jamais deux selections différentes dans le même panneau.

`--scope approaches` produit la comparaison des approches et des versions pour
un modèle (`--model`, `--selection`) dans `results/plots/approaches/`.

### Produire une sortie de test

```bash
python -m ocr_repair predict \
  --split test --final \
  --tag final-ministral-approche-a \
  --model ministral-3:3b --method approche-a --prompt-version v2
```

`--final` est obligatoire : c'est la confirmation que les prompts sont figés.
Sortie : `runs/final-ministral-approche-a/predictions/....jsonl` + `manifest.json`
(modèle, endpoint, hash des prompts, SHA-256 de la référence et des sorties).

`--prompt-version` accepte une liste, comme `tune` : `--prompt-version v1,v2,v3`
ou `--prompt-versions v1,v2,v3`. Chaque couple (méthode, version) écrit son
propre fichier, avec la version dans le nom, et son `prompt_digest` dans le
manifeste. Sur `test --final`, plusieurs systèmes signifient plusieurs scores de
test : le CLI affiche un avertissement, et un seul doit rester le résultat
final. Sur `masked-test`, une soumission reste un modèle, une méthode et une
version.

### Scorer une sortie de test

```bash
python -m ocr_repair score \
  --reference HIPE-OCRepair-2026-data/data/v0.9/icdar2017/fr/hipe-ocrepair-bench_v0.9_icdar2017_v1.1_test_fr.jsonl \
  --hypothesis runs/final-ministral-approche-a/predictions/hipe-ocrepair-bench_v0.9_icdar2017_v1.1_test_fr__ministral-3-3b__approche-a__v2.jsonl \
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
La stratégie et les rappels d'une version entrent dans l'empreinte : changer
`stateless` en `conversation` change le digest.

## Cache

Chaque réponse est mise en cache dans `cache/omniroute/`, indexée par
`(endpoint, modèle, prompt système, texte, mode JSON, température)`.
`chat_messages` (v4) indexe sur l'historique complet au lieu du couple
système/texte. Relancer un run ne repaie que les documents ou prompts nouveaux.
`--no-cache` désactive le cache. Une puce de cache de v1 reste valide : le
format de clé de `chat` n'a pas changé.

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
