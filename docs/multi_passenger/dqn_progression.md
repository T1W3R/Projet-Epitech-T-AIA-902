# Progression Deep Q-Learning (DQN) - Multi-Passager

## Contexte
L'environnement classique `Taxi-v3` a été étendu à deux passagers. Contrairement à Q-Learning tabulaire qui peut "simplement" sauvegarder les valeurs de l'entièreté des 14 400 états sans perdre de vue les statistiques de succès peu fréquents, un réseau de neurones cherche à généraliser et approximer ces valeurs à partir de ses découvertes.

---

## Tentative 1 — Architecture Initiale & Plateau à -400 Steps

Au cours des premiers entraînements sur l'environnement multi-passager, la courbe de convergence du DQN montrait un blocage (plateau) à 400 steps (notre limite maximale `truncated=True`), avec une récompense minimale (vers les -400 ou pire si actions illégales). Il semblait ne plus rien apprendre et finissait par s'enfermer dans une boucle infinie ou un état statique.

### Causes Analysées :
1. **La Rareté des Récompenses (Sparse Rewards)** :
   Dans l'implémentation initiale, le robot ne récupérait la *seule* véritable récompense positive de l'épisode `+40` qu'une fois la tâche intégrale des deux passagers complètement réussie de A à Z.
   - Pire encore, **déposer correctement un seul passager** rapportant initialement `reward = -1` ne laissait au réseau **aucun gradient positif de comportement**.

2. **Dimensions de Réseau et Exploration Défaillante** :
   - La descente d'`epsilon` (taux d'exploration aléatoire) pour ce DQN était trop abrupte `(0.99)`. En une poignée d'épisodes de hasard, il stoppait de découvrir de nouvelles trajectoires.
   - Sa `memory` (buffer de replay) de 10 000 états n'était pas assez grande.

### Résolutions Apportées :

1. **Récompenses Intermédiaires (Dense Rewards)** : `+10` pickup, `+20` dropoff, `+40` victoire finale.

2. **Refonte Architecturale (coordonnées continues)** : Le réseau a été réécrit pour décoder l'environnement en un **vecteur de coordonnées physiques continues** normalisées. Le réseau peut désormais mathématiquement "mesurer" la distance géométrique entre lui et les passagers sur la grille.

3. **Potential-Based Reward Shaping (Andrew Ng)** : Un "Gradient Magnétique" a été implémenté. À chaque pas, la distance de Manhattan entre le taxi et l'objectif cible est calculée. Se rapprocher octroie un micro-bonus, s'éloigner donne un micro-malus.
   - *Correction de l'Effet Élastique (Zero-Sum Potential)* : Le calcul utilise des **Phases Modulées Strictes**, ciblant d'abord le Passager 1 exclusif, puis sa Destination, puis le Passager 2.

4. **Corrections structurelles DQN** : `learning_rate` réhaussé à `2e-3`, `memory_size` quintuplée (50 000).

**Résultat :** Amélioration -1550 → -494 sur 500 épisodes. Mais l'agent complétait toujours 0 missions (Steps = 400 systématiquement).

---

## Session de Débogage Avancé – 04/03/2026

Après plusieurs semaines de plateau persistant, une session d'analyse intensive a été menée en exploitant de nouvelles métriques détaillées.

### Nouvelles Métriques Ajoutées (MetricsTracker + Runner)

Pour comprendre ce que le modèle faisait *vraiment* à l'intérieur des épisodes, 6 nouvelles métriques ont été ajoutées au tracking :
- **`loss`** : La valeur du SmoothL1Loss par épisode (indique si le réseau converge)
- **`q_values`** : La moyenne des Q-values de la politique (indique la qualité estimée)
- **`pickups`** : Nombre de ramassages légaux réussis par épisode
- **`dropoffs`** : Nombre de dépôts légaux réussis par épisode
- **`invalid_actions`** : Nombre d'actions illégales (pickup/dropoff au mauvais endroit)
- **`true_rewards`** : Récompense brute sans shaping, pour mesure propre

### Diagnostic Factuel par les Métriques

Le premier run de 500 épisodes avec les nouvelles métriques a révélé :

| Épisode | True_R | Q-Val | InvAct (sur 400 steps) | Picks | Drops |
|---------|--------|-------|------------------------|-------|-------|
| 0 | -1588 | -3.8 | **133** | 0.0 | 0.0 |
| 100 | -1599 | -1.5 | 132 | 0.3 | 0.0 |
| 300 | -855 | -12.6 | 51 | 0.5 | 0.1 |
| 499 | -634 | -23.6 | **27** | 0.2 | 0.0 |

**Conclusion diagnostique :** L'amélioration de -1588 → -634 venait *exclusivement* de la réduction des actions invalides, pas d'une navigation intentionnelle.

### Bug Identifié : Epsilon Conditionnel

L'epsilon ne décroissait que si le buffer contenait plus de 50 expériences positives. Avec des pickups si rares, cette condition restait souvent non remplie → epsilon bloquait à 1.0. **Corrigé → décroissance inconditionnelle à chaque épisode.**

### Bug Identifié : Destinations Absentes du Vecteur d'État

Lors de l'analyse des résultats du run avec 10 features, les `Drops` restaient quasi nuls malgré les `Picks` à 0.3–0.5. La cause : le vecteur d'état initial (10 dimensions) ne contenait **pas les coordonnées de destination** des passagers.

```python
# Avant (10 dims) — INCOMPLET
[taxi_r, taxi_c, p1_r, p1_c, p1_in_taxi, p1_delivered, p2_r, p2_c, p2_in_taxi, p2_delivered]

# Après (14 dims) — COMPLET
[taxi_r, taxi_c, p1_r, p1_c, p1_in_taxi, p1_delivered, p1_dest_r, p1_dest_c,
                  p2_r, p2_c, p2_in_taxi, p2_delivered, p2_dest_r, p2_dest_c]
```

### Résultats Comparatifs des 3 Runs de 500 Épisodes

| Architecture | True_R final | Loss final | InvAct final | Drops max |
|---|---|---|---|---|
| Ancien `forward()` complexe (16D intégré réseau) | -634 | 0.056 | 27 | 0.1 |
| 10D `get_features()` + eps fixe | -502 | 0.028 | 12 | 0.1 |
| **14D `get_features()` + dest + eps fixe** | **-494** | **0.003** | **11** | **0.2** |

---

## Tentative 2 — Curriculum Learning (05/03/2026)

### Motivation
L'agent atteignait ~-400 de reward mais ne complétait jamais de mission (timeout à 400 steps). L'hypothèse : la tâche complète (2 passagers, départ aléatoire) était trop complexe pour être apprise directement. Un apprentissage par étapes (curriculum) a été implémenté.

### Architecture Curriculum v1 (3 stages)

| Stage | Description | Critère d'avancement |
|---|---|---|
| Stage 1 — Pickup School | Taxi ≤ 3 pas Manhattan de P1, P2 pré-livré | pickups moyens ≥ 0.7 sur 50 épisodes |
| Stage 2 — Delivery School | P1 déjà dans le taxi, P2 pré-livré | dropoffs moyens ≥ 0.7 sur 50 épisodes |
| Stage 3 — Full Mission | 2 passagers, départ aléatoire complet | — (jusqu'à fin du budget) |

Configuration : 1500 épisodes totaux, 500 max par stage.

### Résultats v1

- **Bonne nouvelle :** La courbe de reward monte plus vite qu'en DQN standard (meilleur amorçage).
- **Problème (Catastrophic Forgetting) :** À partir de l'épisode ~800 (Stage 3), la reward **décroche violemment** (chute à ~-670 à l'épisode 1250) avant de remonter partiellement. Le modèle "oublie" les compétences des stages précédents lors du distribution shift brutal Stage 2 → Stage 3.
- **Overestimation des Q-values :** Les Q-values explosent vers +50 en fin de run (réseau instable). La loss remonte à 0.07 en Stage 3.
- **Bilan :** Le curriculum améliore l'amorçage mais ne bat pas le DQN vanilla en performance finale à cause du catastrophic forgetting.

### Améliorations Implémentées (Curriculum v2)

Pour corriger le catastrophic forgetting et l'overestimation :

1. **Double DQN** : Découpler la sélection d'action (policy_net) de l'évaluation de Q-value (target_net). Réduit drastiquement l'overestimation.

2. **Replay Buffer Mixte (anti-forgetting)** : À chaque transition de stage, la mémoire courante est gelée. En Stage 3, 25% du batch est tiré des mémoires des stages précédents.

3. **Stage 2.5 (Transition)** : Un stage intermédiaire alterne aléatoirement entre les resets de Stage 1 et Stage 2 pour lisser le distribution shift avant la Full Mission.

4. **LR Scheduler** : Le learning rate est automatiquement réduit (×0.3) à l'entrée en Stage 3 pour éviter de déstabiliser les poids appris.

5. **Hyperparamètres curriculum-spécifiques** : `lr=2e-4`, `epsilon_decay=0.997`, `memory_size=100000`, `target_update=20`.

### Résultats v2 (2000 épisodes, 4 stages × 400 max)

- **Reward :** Plateau stable à ~-400 sans aucune chute catastrophique ✅
- **Q-Values :** Négatives et décroissantes (~-5 → -45), pas d'explosion ✅ (Double DQN efficace)
- **Loss :** Décroissance continue jusqu'à 0.022, ne remonte pas en Stage 3 ✅
- **Steps :** Descendent jusqu'à ~310 en Stage 2 (l'agent finit des épisodes avant la limite), mais restent à 400 en Stage 3.
- **Bilan :** Stabilité parfaite, catastrophic forgetting résolu. L'agent ne dépasse toujours pas -400 en Full Mission — il ne complète aucune mission à 2 passagers. Le réseau gaspille encore de la capacité à évaluer des actions impossibles (murs, pickup illégal).

---

## Tentative 3 — Applied RL : Action Masking + Refonte État + Récompenses Propres (05/03/2026)

### Motivation

Malgré la stabilité du Curriculum v2, l'agent ne complète toujours aucune mission. Diagnostic approfondi :
- **Gaspillage réseau :** Le DQN évalue des actions structurellement impossibles (marcher dans un mur, pickup sans passager) et doit apprendre lui-même à les éviter — une capacité qui ne sert à rien stratégiquement.
- **Cécité de phase :** Les 14 dimensions continues ne donnent pas au réseau un signal binaire clair de la phase courante (suis-je en train de chercher P1 ? P2 ? L'ai-je déjà ?).
- **Reward Shaping toxique :** Le shaping basé sur la distance Manhattan crée des optimums locaux (le taxi "rôde" près d'un passager pour maximiser les micro-bonus de proximité sans jamais exécuter le pickup).

### Changements Implémentés

#### 1. Action Masking
L'environnement expose une méthode `get_valid_actions()` qui retourne le masque des actions légales selon l'état courant. Lors de la sélection d'action, les Q-values des actions illégales sont remplacées par `-1e9` avant le `argmax()`. Le DQN n'explore et n'optimise plus que sur l'espace des actions réellement exécutables.

Règles de masquage :
- Mouvements vers un mur ou hors-limites → masqué
- Pickup si aucun passager n'est sur la case courante → masqué
- Pickup si le taxi est déjà plein (capacité = 1 passager simultané) → masqué
- Dropoff si le taxi est vide ou sur une mauvaise case → masqué

#### 2. Vecteur d'État Étendu à 18 dimensions

```python
# Avant (14 dims) — cécité de phase partielle
[taxi_r, taxi_c,
 p1_r, p1_c, p1_in_taxi*, p1_delivered*, p1_dest_r, p1_dest_c,
 p2_r, p2_c, p2_in_taxi*, p2_delivered*, p2_dest_r, p2_dest_c]
# *: présents mais noyés dans les 14 features continues

# Après (18 dims) — flags de phase explicites dédiés
[taxi_r, taxi_c,
 p1_r, p1_c, p1_dest_r, p1_dest_c,       # 4 dims géométriques P1
 p2_r, p2_c, p2_dest_r, p2_dest_c,       # 4 dims géométriques P2
 p1_in_taxi, p1_delivered,               # 2 flags binaires stricts P1
 p2_in_taxi, p2_delivered,               # 2 flags binaires stricts P2
 n_in_taxi/2.0,                          # charge normalisée
 phase_pickup_p1, phase_pickup_p2,       # signal de phase cible
 steps_norm]                             # pression temporelle
```

Les 4 flags binaires en fin de vecteur sont isolés pour que le réseau puisse directement "switcher" ses poids d'un objectif à l'autre sans interférence avec les features géométriques.

#### 3. Récompenses Propres (Sans Shaping Distance)

Suppression de tout reward shaping basé sur la distance Manhattan. Récompenses strictement événementielles :

| Événement | Récompense |
|---|---|
| Step normal | -1 |
| Pickup réussi | +10 |
| Dropoff réussi | +20 |
| Mission complète (2 passagers) | +40 bonus (en sus du dernier dropoff) |
| Action invalide | -10 |

#### 4. Paramètres Bellman
- Gamma : **0.995** (vision long terme renforcée pour épisodes longs)
- Replay Buffer : **50 000** minimum
- Pas de curriculum dans ce run initial — DQN standard pour valider l'approche en isolation.
