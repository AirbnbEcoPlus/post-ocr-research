En pleine utilisation de qwen3.5:9b

MaxRSS / AveRSS (6850496K ≈ 6,85 Go) : Mémoire RAM système (CPU) maximale et moyenne consommée par le processus. Ce chiffre est très bas par rapport aux 32 Go alloués.

• GPU 0 (NVIDIA L40S) : Charge 100 % : La carte graphique dédiée au modèle calcule activement une réponse.
• VRAM 24097 MiB / 46068 MiB : Le modèle et son cache mémoire occupent exactement 24,1 Go sur les 46 Go utilisables de la carte (grâce au réglage --gpu-memory-utilization).
• Temp 65 | Conso 296.39 W : Température de fonctionnement normale en pleine charge (65 °C) et consommation électrique instantanée (environ 296 Watts sur 350 W max).


• Requêtes actives : 1.0 en cours | 0.0 en attente : Une requête est actuellement en cours de génération et personne n'attend dans la file.
• Occupation KV Cache : 0.0% : Pourcentage de mémoire dédiée au contexte des conversations en cours (très faible ici car une seule requête courte est active).
• Tokens traités : 5744 (prompt) | 3954 (générés) : Compteur cumulé depuis le démarrage du serveur (5 744 tokens lus en entrée et 3 954 tokens produits en sortie).


le modèle sur une l40s tourne a 44 tok/s




en repos aucun changement seul la charge gpu reste a 0%