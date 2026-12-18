import unittest

from xml.etree import ElementTree

import maze_visualizer as m


class MazeTests(unittest.TestCase):

    # Test 1 - correct file format

    def test_format(self):

        invalid_maps = [
            "",
            "AB\n#",
            "AAB",
            "A#",
            "A.B",
            "ABB"
        ]

        for text in invalid_maps:

            with self.assertRaises(ValueError):
                m.parse(text)

        self.assertEqual(
            m.parse(" A B \r\n"),
            [" A B "]
        )

    # Test 2 - unreachable finish

    def test_unreachable(self):

        for algorithm in m.ALGORITHMS:

            result = m.solve(
                ["A#B"],
                algorithm
            )

            self.assertEqual(
                result.path(result.goal),
                []
            )

    # Test 3 - shortest path

    def test_shortest_path(self):

        maze = [
            "A#B",
            "   "
        ]

        for algorithm in ("BFS", "A*"):

            result = m.solve(
                maze,
                algorithm
            )

            self.assertEqual(
                result.distance[result.goal],
                4
            )

    # Test 4 - explore all branches

    def test_explore_all(self):

        result = m.solve(
            ["AB  "],
            exhaustive=True
        )

        self.assertEqual(
            len(result.order),
            4
        )

    # Test 5 - generated mazes

    def test_generated_mazes(self):

        for i in range(12):

            rows = m.generate(
                14 + i,
                21,
                i
            )

            bfs = m.solve(rows, "BFS")

            for algorithm in m.ALGORITHMS:

                result = m.solve(
                    rows,
                    algorithm
                )

                route = result.path(
                    result.goal
                )

                self.assertEqual(
                    route[0],
                    (1, 1)
                )

                self.assertEqual(
                    route[-1],
                    result.goal
                )

                for (r, c), (y, x) in zip(
                    route,
                    route[1:]
                ):

                    self.assertEqual(
                        abs(r - y) + abs(c - x),
                        1
                    )

                    self.assertNotEqual(
                        rows[y][x],
                        "#"
                    )

                if algorithm != "DFS":

                    self.assertEqual(
                        len(route) - 1,
                        bfs.distance[bfs.goal]
                    )

    # Test 6 - personal maze and export

    def test_personal_maze(self):

        rows = m.parse(
            m.HOME.read_text(
                encoding="utf-8-sig"
            )
        )

        result = m.solve(rows)

        self.assertIn(
            result.goal,
            result.distance
        )

        self.assertIn(
            ".",
            m.solution(rows, result)
        )

        svg = m.solution(
            rows,
            result,
            True
        )

        ElementTree.fromstring(svg)

    # Test 7 - automatic map discovery

    def test_map_discovery(self):

        found = m.maps(m.HERE)

        self.assertIn(
            m.HOME,
            found.values()
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)