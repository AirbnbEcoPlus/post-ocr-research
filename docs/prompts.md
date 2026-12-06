# Prompts — versions, choix et mesures

Document de référence pour `ocr_repair/prompts.py`. Il décrit chaque prompt en
service, les corrections apportées au fil des itérations, et les mesures qui
les ont motivées.

Deux avertissements avant de lire.

**Les mesures citées sont des mesures de réglage**, faites sur `train`, avec
`openrouter/qwen/qwen3.5-9b`, `--no-think`, température 0. Ce ne sont pas des
scores finaux.

**La plupart des itérations n'ont rien apporté.** Sur environ quinze variantes
testées, une seule formulation a déplacé le score de façon cohérente : la règle
de forme (voir §2). Les écarts entre versions valent 0,0005 à 0,003 de cMER,
alors qu'un seul document à listes de prix peut peser 0,11 à lui seul. Ce
document le dit explicitement à chaque fois, plutôt que de présenter du bruit
comme un progrès.

---

## 1. Tableau des versions en service

| version | approche A | approche B | digest | stratégie B |
|---|:---:|:---:|---|---|
| `v1` | oui | oui | `6679e86abd1c` | `stateless` |
| `v2` | oui | oui | `e6d401249716` | `stateless` |
| `v3` | oui | oui | `a9f8846f5a7a` | `cumulatif` |
| `v4` | — | oui | `21c99f673690` | `conversation` |

`v4` ne couvre pas l'approche A : un seul appel ne justifie pas un jeu de
consignes de conversation. Le CLI saute ce couple et refuse
`predict --method approche-a --prompt-version v4`.

Le digest est le SHA-256 tronqué du dictionnaire complet de la version, clés
internes (`_strategie`, `_rappels`) comprises. Deux versions aux textes
identiques mais aux stratégies différentes ont donc deux digests distincts :
`v3-B` et `v4-B` ne peuvent pas se confondre dans les noms de fichiers.

---

## 2. Le seul levier qui a fonctionné : la règle de forme

C'est la découverte centrale de ces itérations, et elle mérite d'être posée
avant le détail des prompts.

### Le problème mesuré

Sur 50 documents, l'approche A en `v1` produit 1 411 éditions. Leur
répartition, alignée mot à mot :

| type d'édition | nombre | effet |
|---|---:|---|
| 1 mot, 1 caractère changé | 393 | bénéfique |
| 1 mot, 2 caractères changés | 73 | bénéfique |
| 1 mot, longueur ±1 | 898 | bénéfique |
| 1 mot réécrit | 47 | risqué |
| ajout / suppression de mot | 0 | — |
| bloc déplacé ou réécrit | 0 | — |

Les trois premières lignes sont ce qui fait gagner A contre la baseline. Les
autres sont du bruit, ou pire.

Le problème n'est pas là où on l'attendait. En mesurant un document (44_370),
on voit `V2` réécrire le contexte autour des mots ciblés :

```
entrée : « rue de Prêtres 8. n° 17. »   → V2 : « rue de la Paix »
entrée : « 71 1 Prime »                 → V2 : « 71 1/2 »
entrée : « Passée »                     → V2 : « Passée » (mais ponctuation ajoutée)
```

### La formulation qui corrige

Deux phrases, presque identiques :

```
Une correction garde la première et la dernière lettre du mot et sa longueur
à un caractère près. Le reste du texte est recopié à l'identique.
```

C'est une contrainte de **forme**, vérifiable, qui ne laisse pas de marge
d'interprétation. Les formulations qui échouent sont de deux natures :

- les **listes d'interdits** (« ne réécris pas de bloc, ne déplace rien, ne
  touche pas à… ») : elles remplissent le prompt d'exemples de ce qu'il ne
  faut pas faire, et le modèle finit par les produire. Mesuré : `v2` et `v3`
  avec listes donnaient 0.0305 et 0.0308 contre 0.0231 pour `v1` ;
- l'**unité de travail seule** (« un mot à la fois ») : elle donne au modèle
  licence de réécrire autour du mot ciblé.

### Les mesures

Sur `sample50-seed45`, approche A :

| version | digest | cMER micro | commentaire |
|---|---|---:|---|
| v1 | `6679e86abd1c` | 0.0231 | référence |
| v2, règle de forme | `4cd16b48caac` | **0.0226** | meilleure mesure d'A (50 docs) |
| v2 en service | `e6d401249716` | 0.0330 | même règle de forme, mesuré sur 10 docs |
| v3 avec listes d'indices | `fb66ad8fe369` | 0.0280 | listes nuisibles |
| v3 règle de forme + relance | `b21a48743bb7` | 0.0229 | équivalent à v1 |

Le gain réel de la règle de forme est donc de **0,0005 de cMER**, soit −2,2 %
relatif. C'est faible, et la médiane est meilleure que la moyenne : le gain ne
vient pas d'un document exceptionnel.

---

## 3. Approche A — les prompts

L'approche A fait un seul appel : le modèle reçoit le texte OCR brut et rend le
texte corrigé. Il n'y a aucune étape de vérification, aucun garde-fou
d'application. Tout ce que le modèle écrit est conservé.

### `v1` — `approche-a` (563 caractères)

Le point de départ. Consignes générales : corriger seulement l'évidence, ne pas
moderniser, conserver noms propres, accents, nombres, ponctuation, sauts de
ligne. Aucune contrainte de forme.

**Ce qui marche** : c'est le prompt le plus sobre, et il reste la référence.
**Ce qui casse** : rien n'empêche la réécriture de contexte. C'est lui qui
produit les 393 + 898 corrections utiles, mais aussi les réécritures de blocs.

### `v2` — `approche-a` (644 caractères)

Ajoute la règle de forme en remplacement de la longue ligne de `v1` sur les
formes abréviées :

```
Une correction garde la première et la dernière lettre du mot et sa longueur
à un caractère près. Le reste du texte est recopié à l'identique.
```

**Mesure** : 0.0330 sur `sample10-seed45`, seule mesure de ce digest. Attention
à ne pas confondre les digests : `acdcd0299646` est l'ancienne v2 longue
(0.0284 sur 50 documents), `19a75db80684` la première version courte (0.0267
sur 50), `4cd16b48caac` la règle de forme seule — la meilleure mesure d'A sur
50 documents, à 0.0226 — et `e6d401249716` la version en service.

`v2` ne contient **pas** d'interdiction sur les chiffres : c'est `v3` qui
l'ajoute. La version en service garde la ligne « Conserve les noms propres, les
accents, les nombres et la ponctuation », héritée de `v1`.

### `v3` — `approche-a` (664 caractères)

`v2` plus la contrainte sur les chiffres, et deux lignes de `v1` compactées.

**Mesure** : 0.0256 sur `sample50-seed45`, pire que `v1`. Même cause : la
contrainte sur les chiffres.

**Conclusion pratique** : pour l'approche A, la meilleure configuration connue
est la règle de forme **sans** l'interdiction des chiffres. C'est la forme de
`v2`, mesurée à 0.0226 sur 50 documents avec le digest `4cd16b48caac`. `v3`
ajoute la contrainte, et perd.

---

## 4. Approche B — les prompts

L'approche B fait trois appels : `detect` repère des candidats, `propose`
suggère une correction par candidat, `verify` accepte ou refuse. Puis
`apply_verified`, côté code, n'applique une correction que si elle est
acceptée et présente exactement une fois dans le texte.

### Ce que les mesures disent de B

Sur `sample50-seed45`, `v3` (digest `fb66ad8fe369`) :

| groupe | documents | cMER B | cMER baseline |
|---|---:|---:|---:|
| sans candidat détecté | 20 | 0.9362 | 0.9362 |
| avec candidats | 30 | 0.4300 | 0.3923 |

Deux constats :

- **sur 20 documents, `detect` ne trouve rien** et B ne fait rien du tout.
  Ce sont les documents les plus abîmés (baseline médiane 0.0469 contre 0.0076
  pour les autres) : le repérage se tait précisément là où il faudrait agir ;
- **sur les 30 autres, B dégrade** de 0.038 par rapport à la baseline.

Sur les corrections appliquées (453), la répartition est mauvaise :

| catégorie | n | part |
|---|---:|---:|
| correction multi-mots | 240 | 53 % |
| corrige un mot déjà correct | 96 | 21 % |
| mot hors alignement | 74 | 16 % |
| corrige une vraie erreur, bien | 24 | 5 % |
| corrige une vraie erreur, autrement | 19 | 4 % |

### Ce que `verify` fait bien

Une mesure sur les 202 refus de vérification :

| cas | n | part |
|---|---:|---:|
| la correction était la bonne (refus injuste) | 6 | 9 % |
| la correction était fausse (refus juste) | 51 | 76 % |
| le mot était déjà correct | 10 | 15 % |

`verify` rejette donc trois corrections fausses sur quatre. Il rattrape
`86,` → `juin,`, `Jouhàux.` → `Jolibois.`, `Gastalsarrazin` → `Castelsarrasin`.
**Il ne faut pas y toucher** : c'est lui qui empêche B d'être encore pire.

Le vrai défaut est en amont : 135 des 202 refus portent sur des corrections
multi-mots, c'est-à-dire que `propose` continue de proposer des groupes de
mots malgré l'interdiction, et que la vérification passe son temps à les
jeter. C'est du travail perdu.

### `v1` — les trois étages

`detect` : cherche « les mots ou passages probablement erronés », sans limite
de longueur. `propose` et `verify` : règles générales de correction OCR.

**Mesure** : 0.0374 sur `sample10-seed45` (génération `nothink-max8000`), et
0.0357 sur `sample5-seed45`. C'est la référence historique, et le seul run B
qui n'ait jamais été comparé à A sur la même sélection.

### `v2` — les trois étages

`detect` impose un mot unique, plafonné à 30, et exige un indice interne
(glyphe confondu, lettre doublée ou manquante). `propose` et `verify` gardent
les règles générales de `v1` : la règle de forme n'a été appliquée qu'à
l'approche A.

**Mesure** : 0.0401 sur `sample10-seed45`. Les candidats multi-mots chutent
(97 → 19 sur un échantillon), mais le score ne s'améliore pas.

### `v3` — les trois étages (version courante)

Quatre changements, chacun motivé par une mesure :

1. **`detect` apprend à découper** au lieu d'interdire les groupes. C'est la
   correction la plus importante : au lieu de « jamais deux mots » (qui faisait
   renoncer le modèle), le prompt dit « une erreur qui semble porter sur un
   groupe se traite mot par mot : `RIO-DE-JANEIRO,` est trois mots, `en-son`
   deux mots ». Objectif : débloquer les 20 documents muets.
2. **`detect` plafonne à 60** au lieu de 30. Avec des mots isolés et
   `max-tokens 12000`, la limite bridait le rappel sans protéger de la
   troncature.
3. **`propose` perd sa clause de renoncement.** « Si tu ne corriges pas un
   candidat, recopie son original » produisait 90 abandons sur 287 candidats.
   Remplacé par « chaque candidat a été signalé parce qu'il contient une
   erreur : ton travail est de la trouver ».
4. **`verify` est inchangé** dans sa logique : c'est l'étage qui fonctionne.

`v3` porte aussi des **rappels** injectés dans le message utilisateur
(`_rappels`), en plus du prompt système. Ils sont volontairement courts et
cohérents avec le prompt système : la version précédente se contredisait
(« élargis le segment avec les mots voisins » alors que le système interdisait
les groupes).

**Statut** : écrit, pas encore mesuré. Digest `a9f8846f5a7a`.

### `v4` — une seule conversation

Même logique que `v3`, mais les trois étages sont trois tours d'une seule
conversation : le modèle voit ses réponses, le texte n'est envoyé qu'au premier
tour.

Deux défauts observés en `v4`, corrigés dans la version courante :

- **emballement du repérage** : sur un document, 105 fragments au lieu de 20,
  ce qui faisait déborder `verify` et échouait le run. Le system prompt rappelle
  maintenant que la limite vaut à chaque tour ;
- **`detect` autorisait des segments de 1 à 6 mots**, ce qui contredisait le
  reste. Il est aligné sur « un mot, découpé ».

**Statut** : écrit, pas encore mesuré. Digest `21c99f673690`. Deux runs
précédents ont échoué sur troncature, et un troisième mesurait 0.0368 sur 5
documents, sans valeur statistique.

---

## 5. Itérations testées puis abandonnées

Section volontairement conservée : elle évite de refaire les mêmes essais.

| itération | idée | résultat | verdict |
|---|---|---|---|
| v2/v3 avec listes d'indices | énumérer les motifs de correction | A : 0.0305 et 0.0308 contre 0.0231 | nuisible |
| V5 | relancer le rappel (« ton travail est de trouver la correction ») | B : 0.0276 contre 0.0273 | sans effet |
| V6 | V5 + interdiction des chiffres | B : 0.0284 | nuisible |
| V3 + chiffres | contraindre les prix et dates | A : 0.0256 contre 0.0229 sans | nuisible |
| `v4` conversation (1re version) | un seul appel pour trois étages | 0.0368 sur 5 docs, 2 échecs de troncature | sans effet, fragile |

Deux enseignements généraux :

- **ajouter une contrainte rend le modèle plus prudent, pas plus juste.** Toutes
  les interdictions testées ont fait baisser le rappel sans améliorer la
  précision ;
- **un prompt long n'est pas un prompt précis.** La corrélation observée sur A
  est nette : `v1` (563 car.) 0.0231, `v2` long (1052 car.) 0.0248,
  `v3` long (1683 car.) 0.0283.

---

## 6. Ce qu'il reste à faire

Par ordre d'utilité mesurable :

1. **Mesurer `v3` et `v4`** sur `sample50-seed45`, contre B `v2`. Indicateurs à
   lire dans les traces, pas le cMER : corrections multi-mots dans `propose`
   (cible : proche de 0), documents sans candidat (cible : moins de 20 sur 50),
   corrections appliquées (cible : plus de 453).
2. **Décider B ou A.** Aucune mesure ne compare A et B sur la même sélection
   avec les mêmes prompts. Tant que ce run n'existe pas, « B est moins bonne »
   reste une impression — sur Ministral 8B, en `v1`, B battait A de moitié
   (0.0446 contre 0.1002).
3. **Arrêter d'itérer sur les prompts de B** si `v3` ne progresse pas malgré le
   découpage. On aurait alors la preuve que le goulot n'est pas la formulation,
   mais le modèle ou le découpage en trois appels.

---

## 7. Note sur les chiffres d'un seul document

`icdar2017_train_fr_79_339` a faussé plusieurs conclusions. C'est un document à
listes de prix et de vins sur plusieurs colonnes, où le modèle s'emballe
périodiquement : il y a produit tantôt 0.0176, tantôt 0.1379 de cMER selon la
version, avec des sorties de +364 caractères et des blocs dupliqués.

Conséquence pratique : à 5 ou 10 documents, ce seul document décide du
classement. Toute conclusion tirée de `sample5` ou `sample10` doit être
considérée comme provisoire, et le test du signe par document est plus fiable
que la moyenne.
