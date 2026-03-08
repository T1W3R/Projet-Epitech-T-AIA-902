# Progression et Optimisation : Q-Learning (Multi-Passagers)

Ce document retrace les problèmes rencontrés et les solutions apportées pour l'agent Q-Learning durant l'avancement du projet.

## Problème rencontré : L'Agent qui boucle sur l'action "Sud" (Comportement répétitif)
Lors des premières évaluations (en particulier dans des environnements avec un nombre limité de steps, ou après une première phase d'exploration), le Q-Learning finissait par adopter une stratégie dégénérée. Arrivé à un certain état, il choisissait l'action "Sud" en boucle de manière absurde jusqu'à l'interruption complète de l'épisode.

**Analyse du problème :**
Le problème venait de la gestion de la fin d'épisode fournie par Gymnasium (`Taxi-v3`). Gym renvoie deux variables de fin : `done` (le passager est bien déposé) et `truncated` (la limite de 200 déplacements est atteinte). 
Dans l'algorithme initial, nous passions la condition `done or truncated` à la fonction de mise à jour (`agent.update`). Conséquence directe : quand l'agent était interrompu par le temps (`truncated`), l'algorithme croyait qu'il était arrivé dans un état final "réel" et utilisait cette fausse information pour bootstrapper ses futures valeurs Q (la valeur du prochain état était considérée comme finale et tronquée à zéro ou mal estimée). Ces fausses cibles de récompense créaient des "pièges" mathématiques dans la Q-Table, forçant le taxi à toujours retourner dans le même mur (répéter la même action) en croyant suivre la route optimale.

**Solution apportée :**
Modification de la boucle d'apprentissage (`runner.py`) pour **ne passer que le vrai signal `done`** à l'agent lors de sa mise à jour de valeur. Le `truncated` sert uniquement à couper la boucle Python, mais ne fausse plus l'équation de Bellman interne au modèle.
