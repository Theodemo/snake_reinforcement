# Snake par Q-Learning

*[English version](README.md)*

![Aperçu](assets/img/main.png)

## Présentation

Ce projet met en œuvre un **agent d'apprentissage par renforcement (Q-Learning)** qui apprend à jouer au Snake.
L'agent se déplace sur une grille 15×15, mange des pommes pour grandir, et apprend à éviter les murs ainsi que son propre corps.
Une visualisation **Pygame** permet d'observer les déplacements de l'agent après l'entraînement.

---

## Structure du projet

```
├── main.py                # Script principal : Q-learning + visualisation
├── data/
│   ├── sprites/
│   │   ├── snake.png      # Sprite du serpent
│   │   └── apple.png      # Sprite de la pomme
│   └── map/
│       └── map_snake.tmx  # Carte du jeu (Tiled Map Editor)
├── test/
│   ├── test_subject.py    # Tests du Snake
│   ├── test_master.py     # Tests du QLearningAgent
│   └── test_runprogram.py # Tests du Trainer et de l'Environment
└── README.md
```

---

## Fonctionnement

### 1. Entraînement (Q-Learning)

L'agent (`Snake`) apprend à atteindre les pommes placées aléatoirement sur la grille tout en évitant les collisions (murs et son propre corps).

**Actions relatives** (par rapport à la direction actuelle) :

| Action | Description |
|--------|-------------|
| 0 | Tout droit |
| 1 | Tourner à droite |
| 2 | Tourner à gauche |

**État encodé** (représentation compacte : 288 états, soit 864 valeurs dans la Q-table avec les 3 actions) :

| Composante | Valeurs | Description |
|------------|---------|-------------|
| danger_tout_droit | 0/1 | Mur ou corps devant |
| danger_droite | 0/1 | Mur ou corps à droite |
| danger_gauche | 0/1 | Mur ou corps à gauche |
| direction | 0-3 | Haut / Droite / Bas / Gauche |
| nourriture_dx | -1/0/1 | Position relative de la pomme en X |
| nourriture_dy | -1/0/1 | Position relative de la pomme en Y |

#### Paramètres d'apprentissage

| Paramètre | Symbole | Valeur | Rôle |
|-----------|---------|--------|------|
| Taux d'apprentissage | alpha | 0,1 | Pondère la mise à jour de la Q-table |
| Facteur de réduction | gamma | 0,9 | Importance des récompenses futures |
| Epsilon initial | epsilon | 1,0 | Exploration maximale au début |
| Epsilon minimum | epsilon_min | 0,01 | Exploration minimale après décroissance |
| Décroissance d'epsilon | epsilon_decay | 0,995 | Réduction progressive de l'exploration |

#### Récompenses

- **Manger une pomme** : `+10`
- **Collision (mur ou corps)** : `-10`
- **Chaque pas** : `-0,01`

### 2. Visualisation (Pygame)

Après l'entraînement, un épisode d'évaluation est lancé avec `epsilon = 0` (exploitation pure).
L'animation affiche la carte, le serpent complet (tous les segments), la pomme et la taille actuelle.

---

## Classes principales

| Classe | Rôle |
|--------|------|
| **`Snake`** | Agent : position, déplacement relatif, croissance, détection des collisions avec lui-même |
| **`Environment`** | Grille, placement aléatoire de la pomme, détection des collisions avec les murs |
| **`QLearningAgent`** | Q-learning : encodage de l'état, choix d'action epsilon-greedy, mise à jour de la Q-table, décroissance |
| **`Trainer`** | Boucle d'entraînement et mode évaluation |
| **`Visualizer`** | Affichage Pygame avec gestion des événements et des FPS |

---

## Lancer le projet

### 1. Installer les dépendances

```bash
pip install pygame pytmx numpy
```

### 2. Lancer l'entraînement

```bash
python main.py
```

### 3. Lancer les tests

```bash
pip install pytest
pytest test/
```

---

## Concepts utilisés

* **Q-Learning** : apprentissage tabulaire fondé sur l'équation de Bellman
* **Epsilon-greedy avec décroissance** : forte exploration au début, puis exploitation progressive
* **État relatif** : représentation compacte fondée sur les dangers et la direction de la nourriture
* **Actions relatives** : tout droit / à droite / à gauche (empêche les demi-tours)

---

## Améliorations possibles

* Sauvegarde et chargement de la Q-table (`numpy.save` / `numpy.load`)
* Graphiques matplotlib pour suivre l'évolution des récompenses
* Passage au **Deep Q-Learning (DQN)** avec PyTorch pour gérer un espace d'états plus riche
* Ajout d'obstacles sur la carte

---

## Licence

Projet libre à usage éducatif.
