"""Turnīra aģents: Q tabula ar savām pazīmēm.

Aģents nemeklē ceļu un nesatur ar roku rakstītu stratēģiju: tas tikai pārvērš `view` pazīmēs
un izvēlas darbību ar lielāko Q vērtību, ko čūska iemācījās treniņā (train.py).
Tabula tiek ielādēta no q_table.json pirmajā gājienā.
"""
import json
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_env import ACTIONS, DIRECTIONS, basic_features, is_deadly, next_cell  # noqa: E402

AGENT_NAME = "Enrijs Q"
TABLE_PATH = Path(__file__).resolve().parent / "q_table.json"
_table = None


def dead_end(view, action):
    """1, ja pēc šīs darbības aiz galvas paliek mazāk brīvu šūnu nekā čūskas garums (strupceļš).

    Tā ir tikai pazīme: ko ar to darīt, čūska izlemj pati."""
    start = next_cell(view, action)
    if is_deadly(view, start):
        return 0                       # briesmas jau atzīmē basic_features
    blocked = set(view.snake[:-1]) | view.walls
    need = len(view.snake)
    seen, todo = {start}, deque([start])
    while todo and len(seen) < need:
        r, c = todo.popleft()
        for dr, dc in DIRECTIONS:
            cell = (r + dr, c + dc)
            if (cell not in seen and cell not in blocked
                    and 0 <= cell[0] < view.height and 0 <= cell[1] < view.width):
                seen.add(cell)
                todo.append(cell)
    return int(len(seen) < need)


def features(view):
    """11 pamatpazīmes + 3 strupceļa pazīmes (taisni, pa labi, pa kreisi)."""
    return basic_features(view) + tuple(dead_end(view, a) for a in ACTIONS)


def key(state):
    return "".join(map(str, state))


def act(view):
    global _table
    if _table is None:
        _table = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
    q = _table.get(key(features(view)))
    return q.index(max(q)) if q else 0
