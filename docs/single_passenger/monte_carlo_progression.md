# Progression et Optimisation : Monte Carlo

Ce document retrace les problèmes rencontrés et les solutions apportées pour l'agent Monte Carlo durant l'avancement du projet.

## Problème rencontré : Non-convergence et Courbes de score divergentes
L'Agent Monte Carlo d'origine proposait des performances médiocres et affichait des courbes d'apprentissage très instables. Les métriques divergeaient même parfois au fil de l'entraînement. Il nécessitait un temps énorme pour apprendre et ne réussissait pas toujours la mission dans la limite des 5000 épisodes.

**Analyse du problème :**
Deux défauts fondamentaux étaient présents dans l'implémentation naïve :
1. **La "Mémoire Biaisée" (Non-Stationnarité)** : L'algorithme initial calculait une moyenne stricte de toutes les récompenses jamais obtenues pour un état donné (`np.mean()`). Étant donné que dans un jeu RL le comportement de l'agent évolue (la politique n'est pas stationnaire), inclure dans la moyenne ses tout premiers échecs catastrophiques et aléatoires du début de l'entraînement empoisonnait sa mémoire à long terme. Sa capacité d'adaptation était extrêmement lente.
2. **Le Bug du "Last-Visit" accidentel** : La théorie implémentée était le "First-Visit MC". Or, l'algorithme parcourait l'historique de l'épisode *à l'envers* (`reversed()`) et enregistrait l'état s'il n'était pas encore dans la liste des visites enregistrées ("visited set"). À cause de l'inversion temporelle de la liste, la "première visite enregistrée" correspondait temporellement à la **dernière visite** sur cette case pendant la partie. Or, si le taxi stagnait sur une case, cette boucle logique effaçait tout raisonnement intermédiaire et falsifiait le Gain cumulé $G$.

**Solution apportée :**
- **Passage à la méthode "Every-Visit MC" avec un pas d'apprentissage constant (Constant-$\alpha$)**. 
- Au lieu de stocker un historique mémoire infini (tableaux lourds en RAM), nous avons rajouté l'hyperparamètre `alpha = 0.1`.
- La mise à jour est devenue itérative (`Q = Q + alpha * (G - Q)`). Cela crée structurellement une moyenne mobile pondérée exponentiellement qui "oublie" peu à peu l'historique ancien pour donner beaucoup plus de poids (10%) aux derniers scores actuels réussis.
- Suppression des calculs complexes d'antériorité de visite pour un algorithme plus léger et réactif. Les courbes ont, grâce à cette modification, prouvé une convergence rapide et comparable à l'algorithme SARSA/Q-Learning lors des évaluations.
