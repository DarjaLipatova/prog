"""Konveja šūnu automāts. Dzīvām šūnām glabā arī vecumu."""
from collections import Counter, deque
import json
from random import random

WIDTH, HEIGHT = 64, 40
OFFSETS = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y]

def inside(x, y):
    return 0 <= x < WIDTH and 0 <= y < HEIGHT


def random_board():
    return {(x, y): 1 for x in range(WIDTH) for y in range(HEIGHT) if random() < 0.26}


def evolve(cells, wrap):
    # Visus kaimiņus skaitām pēc iepriekšējās paaudzes.
    counts = Counter()
    for x, y in cells:
        for dx, dy in OFFSETS:
            nx, ny = x + dx, y + dy
            if wrap:
                nx, ny = nx % WIDTH, ny % HEIGHT
            if inside(nx, ny):
                counts[nx, ny] += 1
    return {p: cells.get(p, 0) + 1 for p, n in counts.items()
            if n == 3 or (n == 2 and p in cells)}


class World:
    def __init__(self, cells=None, wrap=True, generation=0):
        self.cells = dict(cells or {})
        self.wrap = wrap
        self.generation = generation
        self.reset_history()

    def reset_history(self):
        self.history = deque([frozenset(self.cells)], maxlen=64)
        self.period = None

    def step(self):
        self.cells = evolve(self.cells, self.wrap)
        self.generation += 1
        state = frozenset(self.cells)
        self.period = next((i for i, old in enumerate(reversed(self.history), 1)
                            if old == state), None)
        self.history.append(state)

    def save(self, path):
        data = {"size": [WIDTH, HEIGHT], "generation": self.generation,
                "wrap": self.wrap, "cells": [[x, y, a] for (x, y), a in self.cells.items()]}
        path.write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or data.get("size") != [WIDTH, HEIGHT]
                or type(data.get("generation")) is not int or data["generation"] < 0
                or type(data.get("wrap")) is not bool or not isinstance(data.get("cells"), list)):
            raise ValueError("Nederīgs laukuma formāts")
        cells = {}
        for row in data["cells"]:
            if not isinstance(row, list) or len(row) != 3 or any(type(v) is not int for v in row):
                raise ValueError("Nederīga šūna")
            x, y, age = row
            if not inside(x, y) or age < 1 or (x, y) in cells:
                raise ValueError("Nederīga šūna")
            cells[x, y] = age
        return cls(cells, data["wrap"], data["generation"])
