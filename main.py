import os
import random

import pygame as pg
import pytmx
import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TILE_SIZE = 16
GRID_WIDTH = 15
GRID_HEIGHT = 15
WIDTH = GRID_WIDTH * TILE_SIZE
HEIGHT = GRID_HEIGHT * TILE_SIZE
FPS = 10

MAIN_DIR = os.path.split(os.path.abspath(__file__))[0]
DATA_DIR = os.path.join(MAIN_DIR, "data")

# Directions indexees : UP=0, RIGHT=1, DOWN=2, LEFT=3
DIRECTIONS = [(0, -1), (1, 0), (0, 1), (-1, 0)]


# ---------------------------------------------------------------------------
# Snake (agent)
# ---------------------------------------------------------------------------
class Snake:
    def __init__(self):
        self.segments = []
        self.direction = 1
        self.reset()

    def reset(self):
        cx, cy = GRID_WIDTH // 2, GRID_HEIGHT // 2
        self.direction = 1  # commence vers la droite
        self.segments = [(cx, cy), (cx - 1, cy), (cx - 2, cy)]

    def get_head(self):
        return self.segments[0]

    def move(self, action):
        """Deplace le snake.  action : 0=tout droit, 1=tourner a droite, 2=tourner a gauche."""
        if action == 1:
            self.direction = (self.direction + 1) % 4
        elif action == 2:
            self.direction = (self.direction - 1) % 4

        dx, dy = DIRECTIONS[self.direction]
        head_x, head_y = self.segments[0]
        new_head = (head_x + dx, head_y + dy)
        self.segments.insert(0, new_head)
        self.segments.pop()
        return new_head

    def grow(self):
        tail = self.segments[-1]
        self.segments.append(tail)

    def check_self_collision(self):
        return self.segments[0] in self.segments[1:]


# ---------------------------------------------------------------------------
# Environment (grille + pomme)
# ---------------------------------------------------------------------------
class Environment:
    def __init__(self):
        self.grid_width = GRID_WIDTH
        self.grid_height = GRID_HEIGHT
        self.apple = (0, 0)

    def place_apple(self, snake_segments):
        while True:
            pos = (random.randint(0, self.grid_width - 1),
                   random.randint(0, self.grid_height - 1))
            if pos not in snake_segments:
                self.apple = pos
                return

    def is_wall_collision(self, position):
        x, y = position
        return x < 0 or x >= self.grid_width or y < 0 or y >= self.grid_height

    def is_danger(self, position, snake_segments):
        return self.is_wall_collision(position) or position in snake_segments


# ---------------------------------------------------------------------------
# Q-Learning Agent
# ---------------------------------------------------------------------------
class QLearningAgent:
    """
    Etat encode sous forme compacte :
      (danger_tout_droit, danger_droite, danger_gauche,
       direction, nourriture_dx, nourriture_dy)

    Actions relatives : 0=tout droit, 1=tourner a droite, 2=tourner a gauche
    Q-table shape : (2, 2, 2, 4, 3, 3, 3)  ->  864 valeurs
    """

    def __init__(self, alpha=0.1, gamma=0.9, epsilon=1.0,
                 epsilon_min=0.01, epsilon_decay=0.995):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table = np.zeros((2, 2, 2, 4, 3, 3, 3))

    def get_state(self, snake, env):
        head = snake.get_head()
        direction = snake.direction

        dir_straight = DIRECTIONS[direction]
        dir_right = DIRECTIONS[(direction + 1) % 4]
        dir_left = DIRECTIONS[(direction - 1) % 4]

        pos_straight = (head[0] + dir_straight[0], head[1] + dir_straight[1])
        pos_right = (head[0] + dir_right[0], head[1] + dir_right[1])
        pos_left = (head[0] + dir_left[0], head[1] + dir_left[1])

        danger_straight = int(env.is_danger(pos_straight, snake.segments))
        danger_right = int(env.is_danger(pos_right, snake.segments))
        danger_left = int(env.is_danger(pos_left, snake.segments))

        food_dx = 0 if env.apple[0] == head[0] else (1 if env.apple[0] > head[0] else -1)
        food_dy = 0 if env.apple[1] == head[1] else (1 if env.apple[1] > head[1] else -1)

        return (danger_straight, danger_right, danger_left,
                direction, food_dx + 1, food_dy + 1)

    def choose_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(0, 3)
        return int(np.argmax(self.q_table[state]))

    def update(self, state, action, reward, next_state, done):
        current_q = self.q_table[state + (action,)]
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state])
        self.q_table[state + (action,)] = (1 - self.alpha) * current_q + self.alpha * target

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


# ---------------------------------------------------------------------------
# Trainer (boucle d'entrainement)
# ---------------------------------------------------------------------------
class Trainer:
    def __init__(self, episodes=1000, max_steps=200):
        self.agent = QLearningAgent()
        self.snake = Snake()
        self.env = Environment()
        self.episodes = episodes
        self.max_steps = max_steps
        self.rewards_history = []
        self.scores_history = []

    def train(self):
        for episode in range(self.episodes):
            self.snake.reset()
            self.env.place_apple(self.snake.segments)

            total_reward = 0
            score = 0
            state = self.agent.get_state(self.snake, self.env)

            for step in range(self.max_steps):
                action = self.agent.choose_action(state)
                new_head = self.snake.move(action)

                # Collision mur ou auto-collision
                if self.env.is_wall_collision(new_head) or self.snake.check_self_collision():
                    self.agent.update(state, action, -10, state, done=True)
                    total_reward -= 10
                    break

                # Pomme mangee
                if new_head == self.env.apple:
                    reward = 10
                    score += 1
                    self.snake.grow()
                    self.env.place_apple(self.snake.segments)
                else:
                    reward = -0.01

                next_state = self.agent.get_state(self.snake, self.env)
                self.agent.update(state, action, reward, next_state, done=False)
                state = next_state
                total_reward += reward

            self.agent.decay_epsilon()
            self.rewards_history.append(total_reward)
            self.scores_history.append(score)

            if (episode + 1) % 500 == 0:
                avg_reward = np.mean(self.rewards_history[-500:])
                avg_score = np.mean(self.scores_history[-500:])
                print(f"Episode {episode + 1}/{self.episodes} | "
                      f"Avg Reward: {avg_reward:.2f} | "
                      f"Avg Score: {avg_score:.2f} | "
                      f"Epsilon: {self.agent.epsilon:.4f}")

        return self.rewards_history, self.scores_history

    def evaluate(self):
        """Lance un episode avec la politique apprise (epsilon=0)."""
        self.snake.reset()
        self.env.place_apple(self.snake.segments)

        frames = []
        original_epsilon = self.agent.epsilon
        self.agent.epsilon = 0

        state = self.agent.get_state(self.snake, self.env)

        for step in range(self.max_steps):
            frames.append((list(self.snake.segments), self.env.apple))
            action = self.agent.choose_action(state)
            new_head = self.snake.move(action)

            if self.env.is_wall_collision(new_head) or self.snake.check_self_collision():
                frames.append((list(self.snake.segments), self.env.apple))
                break

            if new_head == self.env.apple:
                self.snake.grow()
                self.env.place_apple(self.snake.segments)

            state = self.agent.get_state(self.snake, self.env)

        self.agent.epsilon = original_epsilon
        return frames


# ---------------------------------------------------------------------------
# Visualizer (affichage Pygame)
# ---------------------------------------------------------------------------
class Visualizer:
    def __init__(self):
        pg.init()
        self.screen = pg.display.set_mode((WIDTH, HEIGHT))
        pg.display.set_caption("Snake Q-Learning")
        self.clock = pg.time.Clock()
        self.font = pg.font.SysFont(None, 24)

        sprite_snake = os.path.join(DATA_DIR, "sprites", "snake.png")
        self.image_snake = pg.image.load(sprite_snake).convert_alpha()

        sprite_apple = os.path.join(DATA_DIR, "sprites", "apple.png")
        self.image_apple = pg.image.load(sprite_apple).convert_alpha()

        sprite_map = os.path.join(DATA_DIR, "map", "map_snake.tmx")
        self.map_data = pytmx.load_pygame(sprite_map)

    def display_map(self):
        for layer in self.map_data.visible_layers:
            for x, y, gid in layer:
                tile = self.map_data.get_tile_image_by_gid(gid)
                if tile:
                    self.screen.blit(tile, (x * TILE_SIZE, y * TILE_SIZE))

    def run(self, frames):
        for segments, apple in frames:
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    pg.quit()
                    return
                if event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE:
                    pg.quit()
                    return

            self.display_map()

            # Pomme
            apple_rect = pg.Rect(apple[0] * TILE_SIZE, apple[1] * TILE_SIZE,
                                 TILE_SIZE, TILE_SIZE)
            self.screen.blit(self.image_apple, apple_rect)

            # Snake
            for segment in segments:
                seg_rect = pg.Rect(segment[0] * TILE_SIZE, segment[1] * TILE_SIZE,
                                   TILE_SIZE, TILE_SIZE)
                self.screen.blit(self.image_snake, seg_rect)

            # Score
            score_text = self.font.render(f"Taille: {len(segments)}", True, (255, 255, 255))
            self.screen.blit(score_text, (5, 5))

            pg.display.flip()
            self.clock.tick(FPS)

        pg.quit()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    trainer = Trainer(episodes=5000, max_steps=200)
    rewards, scores = trainer.train()

    print(f"\nScore final moyen (derniers 100 episodes): "
          f"{np.mean(scores[-100:]):.2f}")

    frames = trainer.evaluate()
    print(f"Evaluation: {len(frames)} frames, "
          f"taille finale du snake: {len(frames[-1][0])}")

    visualizer = Visualizer()
    visualizer.run(frames)