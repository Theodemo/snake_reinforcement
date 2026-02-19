import main


def test_snake_init():
    s = main.Snake()
    assert len(s.segments) == 3
    assert s.direction == 1  # RIGHT


def test_snake_move_straight():
    s = main.Snake()
    head_before = s.get_head()
    new_head = s.move(0)  # tout droit (vers la droite)
    assert new_head == (head_before[0] + 1, head_before[1])
    assert len(s.segments) == 3


def test_snake_move_turn_right():
    s = main.Snake()
    cx, cy = main.GRID_WIDTH // 2, main.GRID_HEIGHT // 2
    new_head = s.move(1)  # tourner a droite -> DOWN
    assert new_head == (cx, cy + 1)
    assert s.direction == 2


def test_snake_move_turn_left():
    s = main.Snake()
    cx, cy = main.GRID_WIDTH // 2, main.GRID_HEIGHT // 2
    new_head = s.move(2)  # tourner a gauche -> UP
    assert new_head == (cx, cy - 1)
    assert s.direction == 0


def test_snake_grow():
    s = main.Snake()
    initial_len = len(s.segments)
    s.grow()
    assert len(s.segments) == initial_len + 1


def test_snake_reset():
    s = main.Snake()
    s.move(0)
    s.move(1)
    s.grow()
    s.reset()
    assert len(s.segments) == 3
    assert s.direction == 1


def test_snake_self_collision():
    s = main.Snake()
    assert s.check_self_collision() is False
    # Creer une collision manuellement
    s.segments = [(5, 5), (6, 5), (6, 6), (5, 6), (5, 5)]
    assert s.check_self_collision() is True
