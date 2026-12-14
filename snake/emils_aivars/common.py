"""Kopīgās treniņa funkcijas."""
import random
from agent import HERE, features, greedy
from snake_env import SnakeEnv, ACTIONS, next_cell, is_deadly

MAPS = ['karte_' + str(i) for i in range(1, 6)]
ALL_MAPS = MAPS + ['sava']


def environment(name, seed):
    if name != 'sava':
        return SnakeEnv(name, seed=seed)
    # Sava karte, nemainot pasniedzēja snake_env.py.
    rows = (HERE / 'karte.txt').read_text().split()
    env = SnakeEnv.__new__(SnakeEnv)
    env.height, env.width = len(rows), len(rows[0])
    env.walls = frozenset((r,c) for r,row in enumerate(rows) for c,ch in enumerate(row) if ch == '#')
    r,c = next((r,c) for r,row in enumerate(rows) for c,ch in enumerate(row) if ch == 'S')
    env.start = ((r,c),(r,c-1),(r,c-2))
    env.rng = random.Random(seed)
    env.free = [(r,c) for r in range(env.height) for c in range(env.width) if (r,c) not in env.walls]
    env.reset()
    return env


def distance(view):
    if view.food is None:
        return 0
    return sum(abs(a-b) for a,b in zip(view.snake[0],view.food))


def learn_step(env, table, rng, epsilon, alpha=.15, gamma=.95, extended=False, shaping=False):
    view = env.view()
    state = features(view, extended)
    values = table.setdefault(state, [0.,0.,0.])
    if rng.random() < epsilon:
        action = rng.choice(ACTIONS)
    else:
        best = max(values)
        action = rng.choice([a for a in ACTIONS if values[a] == best])
    target = next_cell(view, action)
    collision = is_deadly(view, target)
    after, reward, done = env.step(action)
    if shaping and not done and reward < 0:
        reward += .08 * (distance(view) - distance(after))
    future = 0 if done else max(table.setdefault(features(after, extended), [0.,0.,0.]))
    values[action] += alpha * (reward + gamma * future - values[action])
    return done


def play(name, seed, table=None, extended=False):
    env = environment(name, seed)
    rng = random.Random(seed)
    while not env.done:
        view = env.view()
        action = rng.choice(ACTIONS) if table is None else greedy(table,view,extended)
        target = next_cell(view,action)
        collision = is_deadly(view,target)
        after, reward, done = env.step(action)
    if reward > 0:
        reason = 'Uzvara'
    elif not collision:
        reason = 'Riņķošana'
    elif target in view.snake[:-1] and target not in view.walls:
        reason = 'Ķermenis'
    else:
        reason = 'Siena'
    return env.score, reason, view.snake[0], after
