# 🧠 Modèles Entraînés (Models Directory)

Ce dossier contient tous les "cerveaux" de nos agents d'Intelligence Artificielle sauvegardés après leur entraînement. Ces fichiers permettent de recharger une IA directement au niveau d'expertise où on l'a laissée, sans avoir à recalculer des milliers d'épisodes.

Vous remarquerez deux extensions de fichiers différentes dans ce projet : `.pkl` et `.pth`. Elles correspondent aux deux grandes familles d'algorithmes que nous avons implémentées.

---

## 1. Le format `.pkl` (Pickle)
**Utilisé par :** Q-Learning Tabulaire, SARSA, Monte Carlo.

* **Qu'est-ce que c'est ?** Pickle est le module de sérialisation natif de Python. Il permet de prendre n'importe quelle variable de la mémoire vive (RAM) et de la "geler" dans un fichier pour la stocker sur le disque dur.
* **Que contient-il ici ?** Pour nos algorithmes tabulaires, l'apprentissage consiste à remplir un immense tableau Excel (une matrice multidimensionnelle `Numpy`, appelée **Q-Table**). Le fichier `.pkl` contient simplement cette gigantesque matrice exacte. Quand le jeu redémarre, Python lit le fichier et remet cette matrice en mémoire. 
* *Exemple : La table de 14 400 x 6 cases de notre Q-Learning Multi-Passagers.*

---

## 2. Le format `.pth` (PyTorch)
**Utilisé par :** Deep Q-Learning (DQN).

* **Qu'est-ce que c'est ?** C'est l'extension conventionnelle et optimisée utilisée par la librairie d'Intelligence Artificielle `PyTorch` (développée par Meta/Facebook) pour sauvegarder les tenseurs et paramètres de Deep Learning.
* **Que contient-il ici ?** Contrairement au Tabulaire, un réseau de neurones n'utilise pas de "Tableau mémoire" avec des tiroirs. Il utilise une formule mathématique géante composée de milliers de connexions (des "poids synaptiques" et des "biais"). Le fichier `.pth` sauvegarde ce que l'on appelle le **`state_dict`**, c'est-à-dire l'état instantané de valeur de toutes les connexions neuronales entraînées de l'agent.
* *Au rechargement : on crée un "Cerveau" vide (DQN) avec PyTorch, et on lui injecte les coefficients mathématiques issus du fichier `.pth` pour qu'il retrouve la configuration de ses connexions.*

---

## 💡 En Résumé :
* **`.pkl`** = *Apprentissage par coeur.* On a sauvegardé un tableau mémoire exhaustif des réponses.
* **`.pth`** = *Apprentissage généralisé.* On a sauvegardé les équations de milliers de connexions mathématiques modélisées en intelligence artificielle.
