import tempfile
import unittest
from pathlib import Path
from life import World, evolve, OFFSETS, WIDTH, HEIGHT, inside
from main import cells_for, NAMES, FAV, COUNTS


class LifeTests(unittest.TestCase):
    def test_all_neighborhoods(self):
        for mask in range(512):
            cells = {(x+5, y+5): 1 for i, (x, y) in enumerate(OFFSETS)
                     if mask & (1 << i)}
            count = len(cells)
            alive = bool(mask & 256)
            if alive:
                cells[5, 5] = 4
            expected = count in (2, 3) if alive else count == 3
            after = evolve(cells, False)
            self.assertEqual((5, 5) in after, expected, mask)
            if expected:
                self.assertEqual(after[5, 5], 5 if alive else 1)

    def test_periods(self):
        for name, period in [("block", 1), ("blinker", 2), ("pulsar", 3), ("101", 5)]:
            w = World(cells_for(name))
            original = set(w.cells)
            for _ in range(period):
                w.step()
            self.assertEqual(set(w.cells), original)
            self.assertEqual(w.period, period)

    def test_glider(self):
        w = World(cells_for("glider"))
        start = set(w.cells)
        for _ in range(4):
            w.step()
        self.assertEqual(set(w.cells), {(x-1, y-1) for x,y in start})

    def test_wrap(self):
        cells = {(WIDTH-1, HEIGHT-1): 1, (0, HEIGHT-1): 1, (WIDTH-1, 0): 1}
        self.assertIn((0, 0), evolve(cells, True))
        self.assertNotIn((0, 0), evolve(cells, False))

    def test_lexicon(self):
        self.assertEqual([COUNTS[n] for n in FAV], [5,3,5,6,6,5,7,6,48,12,7,7,36,60,64,119])
        for name in NAMES:
            cells = cells_for(name)
            self.assertTrue(cells and all(inside(*p) for p in cells), name)
            self.assertEqual(len(cells), COUNTS[name])

    def test_save(self):
        w = World(cells_for("glider"), False)
        w.step()
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            path = Path(tmp) / "test.json"
            w.save(path)
            restored = World.load(path)
            self.assertEqual(restored.cells, w.cells)
            self.assertEqual(restored.generation, 1)
            self.assertFalse(restored.wrap)
            path.write_text("{}")
            with self.assertRaises(ValueError):
                World.load(path)


if __name__ == "__main__":
    unittest.main()
