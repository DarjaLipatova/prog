"""Enia turnīra aģents. Ielādē iemācīto Q tabulu blakus esošā JSON failā."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from snake_env import ACTIONS, basic_features, DIRECTIONS  # noqa: E402

TABLE_PATH = Path(__file__).with_name("q_table.json")

try:
    _payload = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
    _Q = _payload.get("q", {})
    _FEATURES = _payload.get("features", "distance")
except (OSError, ValueError):
    _Q, _FEATURES = {}, "distance"

AGENT_NAME: str = "Enia — Q-learning aģents"


def _key(view):
    base = basic_features(view)
    if _FEATURES == "basic":
        return ",".join(map(str, base))
    head_r, head_c = view.snake[0]
    occupied = set(view.snake[:-1])
    buckets = []
    for turn in (0, 1, -1):
        direction = (view.direction + turn) % 4
        dr, dc = DIRECTIONS[direction]
        r, c, distance = head_r + dr, head_c + dc, 0
        while (0 <= r < view.height and 0 <= c < view.width
               and (r, c) not in view.walls and (r, c) not in occupied):
            distance += 1
            r += dr
            c += dc
        buckets.append(0 if distance <= 1 else 1 if distance <= 4 else 2)
    return ",".join(map(str, base + tuple(buckets)))


def act(view) -> int:
    """Atgriež 0 (taisni), 1 (pa labi) vai 2 (pa kreisi) ar tabulas meklēšanu."""
    values = _Q.get(_key(view), (0.0, 0.0, 0.0))
    return max(ACTIONS, key=lambda action: values[action])
