import main


def test_train_returns_correct_lengths():
    trainer = main.Trainer(episodes=3, max_steps=50)
    trainer.agent.epsilon = 0.0
    rewards, scores = trainer.train()
    assert len(rewards) == 3
    assert len(scores) == 3


def test_evaluate_returns_frames():
    trainer = main.Trainer(episodes=10, max_steps=50)
    trainer.train()
    frames = trainer.evaluate()
    assert isinstance(frames, list)
    assert len(frames) > 0
    segments, apple = frames[0]
    assert isinstance(segments, list)
    assert isinstance(apple, tuple)


def test_environment_place_apple():
    env = main.Environment()
    snake_segments = [(7, 7), (6, 7), (5, 7)]
    env.place_apple(snake_segments)
    assert env.apple not in snake_segments
    assert 0 <= env.apple[0] < env.grid_width
    assert 0 <= env.apple[1] < env.grid_height


def test_environment_wall_collision():
    env = main.Environment()
    assert env.is_wall_collision((-1, 0)) is True
    assert env.is_wall_collision((0, -1)) is True
    assert env.is_wall_collision((15, 0)) is True
    assert env.is_wall_collision((0, 15)) is True
    assert env.is_wall_collision((0, 0)) is False
    assert env.is_wall_collision((14, 14)) is False
