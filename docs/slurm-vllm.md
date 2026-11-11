# Servir `Qwen3.5-9B` avec vLLM sur Morgoth

Ce document explique comment faire tourner le modèle sur le cluster
`morgoth.univ-lr.fr` et le projet **sur ta machine**, les deux se parlant par le
réseau. Il est écrit pour quelqu'un qui n'a jamais utilisé vLLM ni Slurm.

---

## 1. Le montage, en une image

```
┌──────────────────────┐        tunnel SSH        ┌───────────────────────┐
│  TA MACHINE          │  http://127.0.0.1:8000   │  MORGOTH              │
│                      │ ───────────────────────► │                       │
│  python -m ocr_repair│                          │  nœud GPU : vLLM      │
│  (client HTTP)       │                          │  + Qwen3.5-9B         │
└──────────────────────┘                          └───────────────────────┘
```

Deux programmes, deux rôles :

- **vLLM** est un serveur. Il charge les poids du modèle en mémoire GPU et
  expose une API HTTP qui imite celle d'OpenAI (`/v1/chat/completions`).
- **Le projet** est un client. Il envoie du texte, reçoit du texte corrigé. Il
  n'a besoin ni de GPU, ni de torch, ni de vLLM.

C'est exactement le même fonctionnement que tes runs actuels via OmniRoute : la
seule différence est que le serveur t'appartient.

**Conséquence pratique :** tout ce qui touche au projet (cache, résultats,
traces) reste sur ta machine. Sur le cluster, il n'y a que le serveur.

---

## 2. Récupérer les informations du cluster

Morgoth est un cluster Slurm : on ne lance pas un programme directement, on
**soumet un job** qui sera placé sur un nœud de calcul par un ordonnanceur.

Connecte-toi au nœud de tête :

```bash
ssh <ton-login>@morgoth.univ-lr.fr
```

Puis collecte ces cinq informations. Note-les, elles servent plus bas.

```bash
sinfo -s                              # partitions et état des nœuds
sinfo -o "%N %G"                      # noms des GPU par nœud
sacctmgr show assoc user=$USER format=account%30
module avail 2>&1 | grep -i -E "python|cuda"
echo "SCRATCH=$SCRATCH  HOME=$HOME"
```

| Information | Où la trouver | Exemple |
|---|---|---|
| `PARTITION` | `sinfo -s` | `gpu`, `gpu-a100`, `defq` |
| `COMPTE` | `sacctmgr ...` | `monlabo` |
| Nom du GPU | `sinfo -o "%N %G"` | `gpu:l40s:1` ou `gpu:1` |
| Module Python | `module avail` | `python/3.12` |
| Dossier scratch | `echo $SCRATCH` | `/scratch/$USER` |

Si `$SCRATCH` est vide, utilise `$HOME/scratch` et crée-le. Sur la plupart des
clusters, `$HOME` a un quota de quelques Go : 19 Go de modèle n'y tiennent pas.

---

## 3. Deux environnements Python, pas un

Point important, et source d'erreurs pour les débutants : **vLLM et le projet ne
vivent pas dans le même environnement.**

- vLLM a besoin de torch, CUDA, transformers, et impose ses versions.
- Le projet a besoin de numpy, jiwer et du scorer officiel, et se moque de torch.

Mélanger les deux casse l'un ou l'autre. On crée donc deux venv.

### Sur le cluster — l'environnement vLLM

```bash
ssh <ton-login>@morgoth.univ-lr.fr
module load python/3.12 cuda/12.4          # adapter d'après `module avail`
python -m venv ~/venv-vllm
source ~/venv-vllm/bin/activate
pip install --upgrade pip
pip install 'vllm>=0.33'
python -c "import vllm; print(vllm.__version__)"
```

Attends-toi à plusieurs Go de téléchargement. Si le nœud de tête n'a pas
Internet, passe par le proxy indiqué par ton administrateur
(`export https_proxy=...`).

`Qwen/Qwen3.5-9B` déclare l'architecture `Qwen3_5ForConditionalGeneration`. Elle
est enregistrée dans vLLM depuis la **0.33.0**. Avec une version plus ancienne,
vLLM répond `does not support architecture` — c'est le premier truc à vérifier
si le job meurt au démarrage.

### Sur ta machine — l'environnement du projet

```bash
cd ~/Code/school/ocr-recherche
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## 4. Télécharger le modèle

Le modèle fait **~19 Go** en bfloat16 (9,65 G paramètres). Télécharge-le une
fois, sur le nœud de tête, dans le scratch :

```bash
export HF_HOME=$SCRATCH/hf
source ~/venv-vllm/bin/activate
huggingface-cli download Qwen/Qwen3.5-9B
```

Le modèle n'est pas « gated » : pas besoin de token HuggingFace.

Si le cluster n'a pas d'accès Internet depuis les nœuds de calcul, garde
`HF_HOME` identique dans le job et ajoute `export HF_HUB_OFFLINE=1`. vLLM
refusera alors tout téléchargement et échouera vite si le modèle manque, au lieu
de rester bloqué.

---

## 5. Le job serveur

Le fichier `slurm/serve_vllm.sbatch` du dépôt est prêt à l'emploi. Voici ce
qu'il fait, ligne par ligne, parce que c'est ça qu'il faut comprendre.

```bash
#SBATCH --job-name=vllm-qwen35   # nom affiché par squeue
#SBATCH --partition=<PARTITION>  # où le job a le droit de tourner
#SBATCH --account=<COMPTE>       # quel projet est débité
#SBATCH --gres=gpu:1             # « je veux un GPU »
#SBATCH --cpus-per-task=16       # cœurs CPU pour charger le modèle et tokenizer
#SBATCH --mem=96G                # RAM hôte : le chargement passe par là
#SBATCH --time=08:00:00          # durée maximale ; au-delà, Slurm tue le job
#SBATCH --output=logs/vllm-%j.out
```

Ensuite, trois choses :

1. **charger l'environnement** (`module load`, `source venv-vllm/bin/activate`) ;
2. **pointer le cache HF** sur le scratch, sinon le quota `$HOME` explose ;
3. **lancer `vllm serve`** en premier plan, avec `--host 0.0.0.0` pour accepter
   les connexions venant d'un autre nœud.

Les options qui comptent :

| Option | Rôle |
|---|---|
| `--served-model-name qwen3.5-9b` | le nom que le client mettra dans `--model` |
| `--host 0.0.0.0` | écoute sur toutes les interfaces (indispensable pour le tunnel) |
| `--port 8000` | le port HTTP |
| `--dtype bfloat16` | demi-précision, 19 Go au lieu de 38 |
| `--max-model-len 8192` | fenêtre de contexte ; tes documents font ~1000 tokens |
| `--gpu-memory-utilization 0.85` | 85 % des 48 Go de la L40S, le reste pour le système |

Pas de `&` : vLLM reste au premier plan, donc le job reste vivant tant que le
serveur tourne. `scancel` l'arrête proprement.

### Soumettre

```bash
ssh <ton-login>@morgoth.univ-lr.fr
cd ~/ocr-recherche         # ou l'endroit où tu as cloné le dépôt
mkdir -p logs
sbatch slurm/serve_vllm.sbatch
```

`sbatch` répond `Submitted batch job 12345`. Ce numéro est ton `JOBID`.

### Suivre

```bash
squeue -u $USER                    # PENDING puis RUNNING
tail -f logs/vllm-12345.out        # attendre "Uvicorn running on http://0.0.0.0:8000"
```

Le premier démarrage prend 2 à 5 minutes : chargement des 19 Go depuis le
disque, puis compilation des CUDA graphs.

---

## 6. Trouver le nœud et ouvrir le tunnel

Un nœud de calcul est sur un réseau privé, ta machine ne peut pas l'atteindre
directement. On passe par le nœud de tête avec un tunnel SSH.

```bash
# 1. sur quel nœud tourne le job ?
squeue -j 12345 -h -o %N
# → node-0042

# 2. depuis TA machine, ouvre le tunnel (garde la commande ouverte)
ssh -N -L 8000:node-0042:8000 <ton-login>@morgoth.univ-lr.fr
```

`-N` = ne lance pas de shell, juste le tunnel.
`-L 8000:node-0042:8000` = « tout ce que j'envoie sur mon port 8000 local,
transmets-le au port 8000 de node-0042, en passant par morgoth ».

La commande ne rend pas la main : c'est normal, le tunnel est actif. Ouvre un
second terminal pour la suite.

---

## 7. Vérifier que ça répond

Avant de lancer le projet, vérifie le serveur. C'est l'étape qu'on saute et
qu'on regrette.

```bash
curl -s http://127.0.0.1:8000/v1/models
```

Réponse attendue :

```json
{"object":"list","data":[{"id":"qwen3.5-9b","object":"model", ...}]}
```

Puis un vrai appel, minuscule :

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5-9b","max_tokens":20,
       "messages":[{"role":"user","content":"Réponds uniquement: ok"}],
       "chat_template_kwargs":{"enable_thinking":false}}'
```

Si tu vois `"content": "ok"`, le serveur est bon. Tout ce qui casse ensuite est
un problème de client, pas de modèle.

> Sans `chat_template_kwargs`, Qwen3.5 ouvre un bloc ` thinking` et réfléchit
> avant de répondre. Ce n'est pas une erreur, mais l'appel est beaucoup plus
> lent et les tokens de raisonnement consomment ton `max_tokens`. C'est pour ça
> que la commande ci-dessus, et celle de la section 8, le désactivent.

---

## 8. Lancer le projet, en local

```bash
cd ~/Code/school/ocr-recherche
source venv/bin/activate

python -m ocr_repair tune \
  --split train --sample 20 --seed 45 \
  --model qwen3.5-9b \
  --method approche-a \
  --endpoint http://127.0.0.1:8000/v1 \
  --max-tokens 4096 \
  --timeout 120 \
  --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'
```

Quatre détails qui font échouer les débutants :

- **`--model` doit être exactement le `--served-model-name`** du job serveur.
  `qwen3.5-9b`, pas `Qwen/Qwen3.5-9B`. Sinon : `404 model not found`.
- **Pas de `--no-think` avec vLLM.** Ce flag envoie `reasoning_effort: "none"`,
  un champ propre à OmniRoute, que vLLM ne connaît pas. Le bon mécanisme pour
  Qwen3.5 est `--extra-body` avec `chat_template_kwargs`, comme ci-dessus. C'est
  déjà documenté dans le README du projet.
- **`--endpoint` se termine par `/v1`**, sans slash final.
- `--extra-body` remplace entièrement les champs par défaut : si tu en ajoutes
  d'autres plus tard, remets `chat_template_kwargs` dedans.

Les résultats atterrissent dans `results/tuning/` et `runs/tuning/`, comme
d'habitude. Le cache aussi : un run interrompu reprend sans rappeler les
documents déjà traités.

---

## 9. Mesurer temps et mémoire

Ce que tu peux mesurer, et ce que tu ne peux pas.

**Côté client, mesurable :**

```bash
/usr/bin/time -v python -m ocr_repair tune ... 2> mesure.txt
```

Tu obtiens `Elapsed (wall clock) time` et `Maximum resident set size`. Le second
est ridicule (quelques dizaines de Mo) : c'est normal, le client ne fait
qu'envoyer du texte.

**Côté serveur, mesurable sur le nœud :**

```bash
srun --jobid=12345 --overlap --pty bash
nvidia-smi          # mémoire GPU utilisée par vLLM
```

**Non mesurable depuis le client :** la mémoire pic du modèle, l'occupation
GPU, le temps de chargement. Ces chiffres vivent sur la machine qui exécute le
modèle. OmniRoute, Ollama, vLLM : aucun ne les transmet dans la réponse HTTP.
Ce qu'un endpoint OpenAI-compatible renvoie, c'est `usage` (tokens entrée,
sortie, total) et `finish_reason` — le projet ne les stocke pas encore.

---

## 10. Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| Job `PENDING` avec `(Resources)` | GPU occupés | attends, ou `squeue -p <PARTITION>` pour voir la file |
| Job `PENDING` avec `(PartitionTimeLimit)` | `--time` trop long | réduis `--time` |
| `logs/vllm-*.out` vide puis job `FAILED` | `module load` faux | vérifie avec `module avail` |
| `does not support architecture Qwen3_5ForConditionalGeneration` | vLLM < 0.33 | `pip install -U 'vllm>=0.33'` |
| `torch.cuda.OutOfMemoryError` | KV cache trop gros | baisse `--max-model-len` ou `--gpu-memory-utilization` |
| `curl: connection refused` | tunnel absent ou vLLM pas prêt | relis les sections 6 et 7 |
| `curl: empty reply` | `--host` laissé à 127.0.0.1 | mets `--host 0.0.0.0` |
| `404 model not found` | `--model` ≠ `--served-model-name` | aligne les deux |
| Réponses tronquées systématiquement | raisonnement activé | ajoute `--extra-body` de la section 8 |
| Run client qui se fige | tunnel mort | relance `ssh -N -L ...`, le cache reprend |
| `No space left on device` | `HF_HOME` sur `$HOME` | pointe-le sur `$SCRATCH` |

---

## 11. Arrêter et nettoyer

```bash
scancel 12345                      # tue vLLM et libère le GPU
```

Le tunnel se ferme avec `Ctrl-C` dans son terminal. Rien ne tourne plus.

Le cache HuggingFace (19 Go) peut rester dans `$SCRATCH` : il évite de
retélécharger au prochain run. Supprime-le seulement si ton quota scratch
devient un problème.

---

## 12. Si le tunnel est impossible

Certains clusters isolent complètement leurs nœuds de calcul : même le nœud de
tête ne peut pas les joindre. Dans ce cas, lance le client **dans l'allocation
du job** :

```bash
srun --jobid=12345 --overlap --chdir=$PWD bash -lc \
  'source venv/bin/activate && python -m ocr_repair tune \
   --split train --sample 20 --seed 45 --model qwen3.5-9b \
   --method approche-a --endpoint http://127.0.0.1:8000/v1 \
   --max-tokens 4096 --timeout 120 \
   --extra-body '"'"'{"chat_template_kwargs": {"enable_thinking": false}}'"'"''
```

`--overlap` est obligatoire : sans lui, `srun` attend que l'étape vLLM libère
des ressources, et elle n'en libère jamais. Le job semble bloqué, sans message.

Dans ce cas le client tourne sur le cluster : pense à y cloner le dépôt et à y
créer le venv du projet, et redirige `--cache-dir`, `--output-dir` et
`--runs-dir` vers `$SCRATCH`.
