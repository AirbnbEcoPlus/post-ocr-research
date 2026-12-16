# Post-correction OCR — HIPE-OCRepair 2026

**Groupe :** *Postcorrection OCR*
**Groupe M1 :** Adrien Fauré, Mame Faty Seck, Mariem Hchaichi
**Groupe M2 :** Titouan Thérézien, Jeanne Lebeau, Thomas Favreau

Ce projet porte sur la correction automatique de textes OCR français à l'aide
de grands modèles de langage (LLM), dans le cadre du benchmark
**HIPE-OCRepair 2026**. Il compare plusieurs stratégies de correction et
quantifie le gain obtenu par rapport à l'OCR brut.

[Rapport de recherche](./contexte_scientifique.pdf)

## Présentation

Le système reçoit un texte issu d'un OCR bruité et produit une version
corrigée, sans réécriture du contenu. Trois méthodes sont évaluées :

| Méthode | Appels par document | Principe |
|---|---:|---|
| `baseline` | 0 | OCR brut, sans correction ; sert de référence |
| `approche-a` | 1 | Correction directe en une seule passe |
| `approche-b` | 3 | Repérage des erreurs, proposition, puis vérification |

Les prompts sont versionnés (`v1` à `v4`) et identifiés par une empreinte
(`prompt_digest`), ce qui garantit la reproductibilité des runs. Les données
utilisées sont ICDAR2017 (fr) et Impresso-snippets (fr), réparties en trois
splits : `train`, `test` et `masked-test`.

La méthodologie retenue est la suivante : réglage sur `train`, **un unique
score final sur `test`**, puis soumission sur `masked-test`.

## Résultats finaux

Scores obtenus sur le split `test` (100 documents). Les métriques sont des
taux d'erreur : une valeur plus faible est meilleure. `cMER` mesure l'erreur
au niveau caractère et `wMER` l'erreur au niveau mot.

| Jeu de données | Méthode | Version | cMER micro | wMER micro |
|---|---|---:|---:|---:|
| ICDAR2017 | baseline | — | 0.0184 | 0.1051 |
| ICDAR2017 | approche-a | v1 | 0.0092 | 0.0258 |
| ICDAR2017 | approche-a | v2 | **0.0083** | 0.0288 |
| ICDAR2017 | approche-a | v3 | **0.0083** | 0.0284 |
| ICDAR2017 | approche-b | v1 | 0.0130 | 0.0590 |
| ICDAR2017 | approche-b | v2 | 0.0129 | 0.0581 |
| ICDAR2017 | approche-b | v3 | 0.0164 | 0.0849 |
| ICDAR2017 | approche-b | v4 | 0.0146 | 0.0683 |
| Impresso-snippets | baseline | — | 0.0169 | 0.0922 |
| Impresso-snippets | approche-a | v1 | 0.0109 | 0.0473 |
| Impresso-snippets | approche-a | v2 | 0.0109 | 0.0584 |
| Impresso-snippets | approche-a | v3 | **0.0106** | 0.0558 |
| Impresso-snippets | approche-b | v1 | 0.0155 | 0.0781 |
| Impresso-snippets | approche-b | v2 | 0.0202 | 0.0777 |
| Impresso-snippets | approche-b | v3 | 0.0183 | 0.0891 |
| Impresso-snippets | approche-b | v4 | 0.0218 | 0.0850 |

Sur ICDAR2017, la meilleure configuration est l'approche A en v2 ou v3, avec
un cMER de 0.0083 contre 0.0184 pour l'OCR brut, soit une réduction de 55 %.
Sur Impresso-snippets, l'approche A en v3 obtient 0.0106 contre 0.0169, soit
une réduction de 37 %.

## Installation

```bash
git clone git@gitlab.univ-lr.fr:afaure01/ocr-project.git
cd ocr-project

python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-notebooks.txt
```

`requirements.txt` installe le scorer officiel en mode editable.

Le fichier `.env`, non versionné, contient la configuration de l'endpoint :

```bash
cp .env.example .env
# renseigner OPENAI_ENDPOINT_BASE_URL et OPENAI_ENDPOINT_API_KEY
```

Ces variables sont chargées automatiquement au démarrage du moteur.
`OPENAI_ENDPOINT_BASE_URL` est facultative : une valeur par défaut est utilisée
si elle est absente. `HIPE_DATA_ROOT` permet de redéfinir la racine des données
(par défaut `HIPE-OCRepair-2026-data/data/v0.9`).

## Utilisation

### Échantillon de validation

```bash
python -m ocr_repair tune --split train --sample 3 --seed 42 \
  --model ministral-3:3b --methods baseline,approche-a \
  --endpoint http://localhost:11434/v1
```

### Comparaison de modèles et de méthodes sur `train`

```bash
python -m ocr_repair tune --split train --sample 50 --seed 45 \
  --models ministral-3:3b,qwen2.5:7b \
  --methods baseline,approche-a,approche-b \
  --endpoint http://localhost:11434/v1
```

### Production du run final sur `test`

```bash
python -m ocr_repair predict --split test --final \
  --tag final-qwen-a \
  --model qwen3.5-9b \
  --method approche-a --prompt-version v2 \
  --endpoint http://127.0.0.1:8000/v1 \
  --max-tokens 28000 \
  --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'
```

L'option `--final` est obligatoire sur `test` : elle atteste que les prompts
sont figés.

### Évaluation du run final

```bash
python -m ocr_repair score \
  --reference HIPE-OCRepair-2026-data/data/v0.9/icdar2017/fr/hipe-ocrepair-bench_v0.9_icdar2017_v1.1_test_fr.jsonl \
  --hypothesis runs/final-qwen-a/predictions/<fichier>.jsonl \
  --final
```

Le score est enregistré dans `results/final/`. Un score final existant ne peut
être écrasé qu'avec l'option `--force`.

### Analyse des résultats

```bash
jupyter lab notebooks/
```

### Exécution sur le cluster

Le script `slurm/final_impresso_fr.sbatch` lance vLLM puis la prédiction dans
un même job Slurm.

```bash
sbatch slurm/final_impresso_fr.sbatch
squeue -u $USER
tail -f ocr-final-impresso-<JOBID>.out
```

Le job requiert le dépôt complet et le scorer, ainsi que l'image `vllm-openai.sif`. Les variables `PROJECT`,
`PYTHON`, `SIF`, `MAX_TOKENS`, `MAX_MODEL_LEN`, `GPU_UTIL` et `WORKERS`
permettent d'ajuster l'exécution.

## Organisation du dépôt

```text
ocr_repair/                 moteur : CLI, prompts, méthodes, scoring
notebooks/                  analyse et figures
runs/                       sorties des runs (prédictions, traces, manifestes)
results/                    scores de réglage et scores finaux
cache/endpoint-openai/      cache des réponses des modèles
HIPE-OCRepair-2026-data/    données du benchmark (non modifiées)
HIPE-OCRepair-scorer/       scorer officiel
slurm/                      scripts de lancement sur le cluster
```
