"""
5 pēc kārtas (Gomoku 15x15) ar Swap2 — grafiskais interfeiss.

Palaišana:  python gui.py      (gui.py jāatrodas blakus bot.py)

Faila uzbūve
------------
* Session  — tiesnesis un spēles gaita (Swap2 soļi, gājienu secība, uzvaras
             pārbaude). Nezina neko par logiem, tāpēc to var testēt bez GUI.
* App      — tkinter logs: zīmē laukumu, pieņem klikšķus un pogu spiedienus.
             Bota funkcijas izsauc fona pavedienā ar laukuma KOPIJU, lai logs
             nesastingtu, kamēr bots domā.

Visu AI lēmumu pieņemšanu veic bot.py funkcijas — GUI tās tikai izsauc
un attēlo atgriezto rezultātu.
"""

import glob
import importlib.util
import os
import queue
import threading
import time

import bot as own_bot
from bot import get_move, swap2_propose, swap2_respond, swap2_final_choice  # noqa: F401

N = 15
WIN_LEN = 5
EMPTY, X, O = "_", "X", "O"
HUMAN, BOT = "cilvēks", "bots"
OTHER = {X: O, O: X}


# ---------------------------------------------------------------------------
# Botu saraksts (šis bot.py + citi studenti/*/bot.py, ja tādi atrodami)
# ---------------------------------------------------------------------------
def find_bots():
    """Atgriež {nosaukums: modulis}. Pirmais vienmēr ir blakus esošais bot.py."""
    here = os.path.dirname(os.path.abspath(__file__))
    bots = {f"{getattr(own_bot, 'BOT_NAME', 'bot.py')} (šis bot.py)": own_bot}
    own_path = os.path.abspath(own_bot.__file__)
    patterns = [os.path.join(here, "..", "*", "bot.py"),
                os.path.join(here, "studenti", "*", "bot.py")]
    seen = {own_path}
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            path = os.path.abspath(path)
            if path in seen:
                continue
            seen.add(path)
            folder = os.path.basename(os.path.dirname(path))
            try:
                spec = importlib.util.spec_from_file_location(f"gui_bot_{folder}", path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                needed = ("get_move", "swap2_propose", "swap2_respond", "swap2_final_choice")
                if all(hasattr(mod, f) for f in needed):
                    bots[f"{getattr(mod, 'BOT_NAME', folder)} ({folder})"] = mod
            except Exception as exc:                     # bojāts bots nedrīkst apturēt GUI
                print(f"[IZLAISTS] {path}: {exc}")
    return bots


# ---------------------------------------------------------------------------
# Tiesneša palīgfunkcijas
# ---------------------------------------------------------------------------
def new_board():
    return [[EMPTY] * N for _ in range(N)]


def copy_board(board):
    return [row[:] for row in board]


def is_free(board, r, c):
    return isinstance(r, int) and isinstance(c, int) and 0 <= r < N and 0 <= c < N \
        and board[r][c] == EMPTY


def winning_cells(board, r, c):
    """Ja gājiens (r, c) izveidoja >= 5 pēc kārtas, atgriež šīs rindas rūtiņas, citādi None."""
    p = board[r][c]
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        cells = [(r, c)]
        for sgn in (1, -1):
            rr, cc = r + sgn * dr, c + sgn * dc
            while 0 <= rr < N and 0 <= cc < N and board[rr][cc] == p:
                cells.append((rr, cc))
                rr += sgn * dr
                cc += sgn * dc
        if len(cells) >= WIN_LEN:
            return sorted(cells)
    return None


def board_full(board):
    return all(cell != EMPTY for row in board for cell in row)


# ---------------------------------------------------------------------------
# Spēles gaita (bez tkinter)
# ---------------------------------------------------------------------------
class Session:
    """
    Fāzes:
      place  — cilvēks liek atklātnes figūras (self.to_place = gaidāmie simboli)
      choose — cilvēks izvēlas Swap2 darbību vai krāsu (self.choices)
      bot    — gaidām bota atbildi (self.bot_job())
      play   — pamatspēle
      over   — spēle beigusies
    Spēlētāji: 1 = sāk (liek pirmās 3 figūras), 2 = otrais.
    """

    def __init__(self, kinds, bots, swap2=True):
        self.kinds = kinds                  # {1: HUMAN/BOT, 2: HUMAN/BOT}
        self.bots = bots                    # {1: modulis vai None, 2: ...}
        self.board = new_board()
        self.colors = {}                    # {X: 1/2, O: 1/2}
        self.to_move = None
        self.last = None
        self.win = None
        self.opening = set()                # atklātnes rūtiņas (zīmēšanai)
        self.phase = None
        self.to_place = []
        self.choices = []
        self.message = ""
        self.result = ""
        self.job = None                     # (veids, spēlētājs) — ko bots dara pašlaik
        self.timings = []                   # bota gājienu laiki pamatspēlē (sekundes)
        self.numbers = {}                   # (r, c) -> gājiena numurs
        self.history = []                   # pamatspēles gājieni (r, c) atsaukšanai
        self.winner = None                  # 1 / 2 / 0 (neizšķirts), kad spēle beigusies
        if swap2:
            self._start_propose()
        else:
            # parastā spēle bez Swap2: 1. spēlētājs ar X sāk uz tukša laukuma
            self.colors = {X: 1, O: 2}
            self._begin_play(X, "Spēle bez Swap2.")

    # --- palīgi ---
    def name(self, player):
        if self.kinds[player] == HUMAN:
            return "Tu"
        return f"Bots {player}" if self.kinds[1] == self.kinds[2] else "Bots"

    def player_of(self, sym):
        return self.colors[sym]

    def _put(self, r, c, sym):
        self.board[r][c] = sym
        self.numbers[(r, c)] = len(self.numbers) + 1
        self.last = (r, c)

    def time_stats(self):
        """(vidējais, maksimālais, skaits) bota gājienu laikiem vai None."""
        if not self.timings:
            return None
        return sum(self.timings) / len(self.timings), max(self.timings), len(self.timings)

    def _ask_bot(self, kind, player, message):
        self.phase = "bot"
        self.job = (kind, player)
        self.message = message

    def _fail(self, player, text):
        self.phase = "over"
        self.job = None
        self.winner = 3 - player
        self.result = f"{self.name(player)} kļūda: {text}"
        self.message = self.result

    # --- Swap2 1. solis ---
    def _start_propose(self):
        if self.kinds[1] == HUMAN:
            self.phase = "place"
            self.to_place = [X, X, O]
            self.message = "Swap2: novieto divus X un vienu O. Tagad: X"
        else:
            self._ask_bot("propose", 1, f"{self.name(1)} izvieto sākuma figūras...")

    # --- Swap2 2. solis ---
    def _start_respond(self):
        if self.kinds[2] == HUMAN:
            self.phase = "choose"
            self.choices = [("Ņemt X", "TAKE_X"), ("Ņemt O", "TAKE_O"),
                            ("Novietot vēl X un O", "PLACE_TWO")]
            self.message = "Swap2: izvēlies krāsu vai novieto vēl divas figūras"
        else:
            self._ask_bot("respond", 2, f"{self.name(2)} izvērtē sākuma pozīciju...")

    def _apply_response(self, action):
        if action == "TAKE_X":
            self.colors = {X: 2, O: 1}
            self._begin_play(O, f"{self.name(2)} izvēlējās X.")
        elif action == "TAKE_O":
            self.colors = {X: 1, O: 2}
            self._begin_play(O, f"{self.name(2)} izvēlējās O.")
        elif action == "PLACE_TWO":
            if self.kinds[2] == HUMAN:
                self.phase = "place"
                self.to_place = [X, O]
                self.message = "Swap2: novieto vēl vienu X un vienu O. Tagad: X"
            else:
                self._start_final()
        else:
            self._fail(2, f"nezināma Swap2 darbība {action!r}")

    # --- Swap2 3. solis ---
    def _start_final(self):
        if self.kinds[1] == HUMAN:
            self.phase = "choose"
            self.choices = [("Spēlēt ar X", "X"), ("Spēlēt ar O", "O")]
            self.message = "Swap2: izvēlies, ar kuru simbolu spēlēsi"
        else:
            self._ask_bot("final", 1, f"{self.name(1)} izvēlas krāsu...")

    def _apply_final(self, sym):
        if sym not in (X, O):
            self._fail(1, f"nederīga krāsas izvēle {sym!r}")
            return
        self.colors = {sym: 1, OTHER[sym]: 2}
        self._begin_play(O, f"{self.name(1)} izvēlējās {sym}.")

    # --- pamatspēle ---
    def _begin_play(self, first, prefix):
        self.phase = "play"
        self.to_move = first
        self._next_turn(prefix + " ")

    def _next_turn(self, prefix=""):
        player = self.player_of(self.to_move)
        if self.kinds[player] == BOT:
            self._ask_bot("move", player, f"{prefix}{self.name(player)} ({self.to_move}) domā...")
        else:
            self.phase = "play"
            self.message = f"{prefix}Tavs gājiens ({self.to_move})"

    def _make_move(self, r, c):
        sym = self.to_move
        self._put(r, c, sym)
        self.history.append((r, c))
        self.win = winning_cells(self.board, r, c)
        if self.win:
            self.phase = "over"
            self.winner = self.player_of(sym)
            self.result = f"{self.name(self.player_of(sym))} ({sym}) uzvar — 5 pēc kārtas!"
            self.message = self.result
        elif board_full(self.board):
            self.phase = "over"
            self.winner = 0
            self.result = "Neizšķirts — laukums ir pilns."
            self.message = self.result
        else:
            self.to_move = OTHER[sym]
            self._next_turn()

    # --- cilvēka darbības ---
    def human_click(self, r, c):
        """Atgriež True, ja klikšķis kaut ko mainīja."""
        if not is_free(self.board, r, c):
            return False
        if self.phase == "place" and self.to_place:
            sym = self.to_place.pop(0)
            self._put(r, c, sym)
            self.opening.add((r, c))
            if self.to_place:
                self.message = self.message.rsplit("Tagad:", 1)[0] + f"Tagad: {self.to_place[0]}"
            elif len(self.opening) == 3:
                self._start_respond()
            else:
                self._start_final()
            return True
        if self.phase == "play" and self.kinds[self.player_of(self.to_move)] == HUMAN:
            self._make_move(r, c)
            return True
        return False

    def can_undo(self):
        """Atsaukt var, ja spēlē cilvēks un pamatspēlē jau ir viņa gājiens."""
        if HUMAN not in self.kinds.values() or self.phase not in ("play", "over"):
            return False
        if not self.colors:
            return False
        human_syms = {sym for sym, pl in self.colors.items() if self.kinds[pl] == HUMAN}
        return any(self.board[r][c] in human_syms for r, c in self.history)

    def undo(self):
        """Atceļ gājienus līdz (ieskaitot) pēdējam cilvēka gājienam."""
        if not self.can_undo():
            return False
        human_syms = {sym for sym, pl in self.colors.items() if self.kinds[pl] == HUMAN}
        while self.history:
            r, c = self.history.pop()
            sym = self.board[r][c]
            self.board[r][c] = EMPTY
            self.numbers.pop((r, c), None)
            if sym in human_syms:
                self.to_move = sym
                break
        self.win = None
        self.winner = None
        self.result = ""
        self.last = self.history[-1] if self.history else None
        self.phase = "play"
        self.message = f"Gājiens atsaukts. Tavs gājiens ({self.to_move})"
        return True

    def human_choice(self, value):
        if self.phase != "choose":
            return
        self.choices = []
        if value in ("TAKE_X", "TAKE_O", "PLACE_TWO"):
            self._apply_response(value)
        else:
            self._apply_final(value)

    # --- bota darbības ---
    def bot_job(self):
        """(funkcija, argumenti) bota izsaukumam vai None. Argumentos vienmēr laukuma kopija."""
        if self.phase != "bot" or not self.job:
            return None
        kind, player = self.job
        mod = self.bots[player]
        b = copy_board(self.board)
        if kind == "propose":
            return mod.swap2_propose, (b,)
        if kind == "respond":
            return mod.swap2_respond, (b,)
        if kind == "final":
            return mod.swap2_final_choice, (b,)
        return mod.get_move, (b, self.to_move)

    def bot_result(self, result, elapsed=0.0, error=None):
        """Pārbauda un piemēro bota atbildi (izsauc galvenajā pavedienā)."""
        if self.phase != "bot" or not self.job:
            return
        kind, player = self.job
        self.job = None
        if kind == "move" and error is None:
            self.timings.append(elapsed)
        if error is not None:
            self._fail(player, f"izņēmums: {error}")
            return
        if kind == "propose":
            if not self._place_stones(result, [X, X, O]):
                self._fail(player, f"nederīgas sākuma figūras {result!r}")
                return
            self._start_respond()
        elif kind == "respond":
            if not isinstance(result, dict) or "action" not in result:
                self._fail(player, f"nederīga Swap2 atbilde {result!r}")
                return
            if result["action"] == "PLACE_TWO":
                if not self._place_stones(result.get("moves"), [X, O]):
                    self._fail(player, f"nederīgi PLACE_TWO gājieni {result.get('moves')!r}")
                    return
            self._apply_response(result["action"])
        elif kind == "final":
            self._apply_final(result)
        else:
            try:
                r, c = result
            except Exception:
                self._fail(player, f"nederīgs gājiena formāts {result!r}")
                return
            if not is_free(self.board, r, c):
                self._fail(player, f"nelegāls gājiens {result!r}")
                return
            self._make_move(r, c)

    def _place_stones(self, moves, expected):
        try:
            moves = list(moves)
            if len(moves) != len(expected) or sorted(m[2] for m in moves) != sorted(expected):
                return False
            tmp = copy_board(self.board)
            for r, c, sym in moves:
                if not is_free(tmp, r, c):
                    return False
                tmp[r][c] = sym
        except Exception:
            return False
        for r, c, sym in moves:
            self._put(r, c, sym)
            self.opening.add((r, c))
        return True


# ---------------------------------------------------------------------------
# Grafiskais logs
# ---------------------------------------------------------------------------
def run_app():
    import math
    import tkinter as tk
    import tkinter.font as tkfont
    from tkinter import ttk

    try:                                   # asāks teksts Windows HiDPI ekrānos
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    # --- krāsu palete (tumšā tēma) ---
    BG = "#0b1020"
    PANEL = "#0f1626"
    CARD = "#151d2f"
    BORDER = "#24304a"
    INPUT = "#1c2640"
    TEXT = "#e6e9f2"
    MUTED = "#8a94ab"
    ACCENT = "#7c5cff"
    ACCENT_H = "#9a82ff"
    DANGER = "#ff4d6d"
    BOARD = "#121a2c"
    GRIDC = "#25324f"
    HOSHI = "#3a4a70"
    X_C = "#ff4d6d"
    O_C = "#3ecbff"
    WIN_C = "#ffd166"
    OPEN_C = "#1b2542"

    CELL = 36
    PAD = 32
    SIZE = 2 * PAD + CELL * N

    def blend(c1, c2, t):
        a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
        b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
        return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))

    X_GLOW = blend(X_C, BOARD, 0.72)
    O_GLOW = blend(O_C, BOARD, 0.72)
    X_DIM = blend(X_C, BOARD, 0.6)
    O_DIM = blend(O_C, BOARD, 0.6)

    def rounded(cv, x1, y1, x2, y2, r, **kw):
        pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
               x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
        return cv.create_polygon(pts, smooth=True, **kw)

    # --- vadīklas ---
    class RoundButton(tk.Canvas):
        """Plakana poga ar noapaļotiem stūriem un hover efektu."""
        STYLES = {
            "primary": (ACCENT, ACCENT_H, "#ffffff"),
            "secondary": (INPUT, "#26324f", TEXT),
            "ghost": (CARD, INPUT, MUTED),
            "danger": ("#3a1a28", "#4a2032", DANGER),
        }

        def __init__(self, parent, text, command, kind="secondary", width=None, height=34, font=None):
            self.font = font
            w = width or (tkfont.Font(font=font).measure(text) + 28)
            super().__init__(parent, width=w, height=height, bg=parent["bg"],
                             highlightthickness=0, bd=0, cursor="hand2")
            self.text, self.command, self.kind = text, command, kind
            self.w, self.h = w, height
            self.enabled = True
            self.hover = False
            self.bind("<Enter>", lambda e: self._set_hover(True))
            self.bind("<Leave>", lambda e: self._set_hover(False))
            self.bind("<ButtonRelease-1>", self._click)
            self.draw()

        def set_kind(self, kind):
            self.kind = kind
            self.draw()

        def set_enabled(self, on):
            self.enabled = on
            self.config(cursor="hand2" if on else "arrow")
            self.draw()

        def _set_hover(self, on):
            self.hover = on
            self.draw()

        def _click(self, _e):
            if self.enabled and self.command:
                self.command()

        def draw(self):
            self.delete("all")
            base, hov, fg = self.STYLES[self.kind]
            if not self.enabled:
                base, fg = blend(base, CARD, 0.6), blend(fg, CARD, 0.55)
            fill = hov if (self.hover and self.enabled) else base
            rounded(self, 1, 1, self.w - 1, self.h - 1, 10, fill=fill, outline="")
            self.create_text(self.w / 2, self.h / 2, text=self.text, fill=fg, font=self.font)

    class Toggle(tk.Canvas):
        """Slēdzis (ieslēgts/izslēgts)."""

        def __init__(self, parent, command=None, value=False):
            super().__init__(parent, width=42, height=24, bg=parent["bg"], highlightthickness=0,
                             cursor="hand2")
            self.value = value
            self.command = command
            self.bind("<ButtonRelease-1>", self._click)
            self.draw()

        def get(self):
            return self.value

        def _click(self, _e):
            self.value = not self.value
            self.draw()
            if self.command:
                self.command()

        def draw(self):
            self.delete("all")
            rounded(self, 1, 2, 41, 22, 10, fill=ACCENT if self.value else INPUT, outline="")
            x = 30 if self.value else 12
            self.create_oval(x - 8, 4, x + 8, 20, fill="#ffffff", outline="")

    class Bar(tk.Canvas):
        """Plāna progresa josla (noteikta vai "domāšanas" animācija)."""

        def __init__(self, parent, width, height=4):
            super().__init__(parent, width=width, height=height, bg=parent["bg"], highlightthickness=0)
            self.w, self.h = width, height

        def show(self, frac=None, phase=0.0):
            self.delete("all")
            rounded(self, 0, 0, self.w, self.h, self.h / 2, fill=INPUT, outline="")
            if frac is not None:
                if frac > 0:
                    rounded(self, 0, 0, max(self.h, self.w * min(1.0, frac)), self.h, self.h / 2,
                            fill=ACCENT, outline="")
            else:
                seg = self.w * 0.3
                x = (phase % 1.0) * (self.w + seg) - seg
                rounded(self, max(0, x), 0, min(self.w, x + seg), self.h, self.h / 2,
                        fill=ACCENT, outline="")

        def clear(self):
            self.delete("all")

    class App:
        def __init__(self, root):
            self.root = root
            root.title("Gomoku · Swap2")
            root.configure(bg=BG)
            root.resizable(False, False)

            fams = set(tkfont.families())
            fam = next((f for f in ("Segoe UI Variable Display", "Segoe UI", "Inter", "SF Pro Text",
                                    "Helvetica Neue", "Cantarell", "DejaVu Sans") if f in fams),
                       "TkDefaultFont")
            self.F = {
                "title": (fam, 17, "bold"), "h": (fam, 10, "bold"), "body": (fam, 10),
                "small": (fam, 9), "btn": (fam, 10, "bold"), "status": (fam, 13, "bold"),
                "score": (fam, 26, "bold"), "coord": (fam, 8), "num": (fam, 10, "bold"),
                "mono": ("Consolas" if "Consolas" in fams else "TkFixedFont", 9),
            }

            self.bots = find_bots()
            self.names = list(self.bots)
            self.session = None
            self.game_id = 0
            self.results = queue.Queue()
            self.thinking = False
            self.series = None
            self.series_count = 10
            self.last_mode = None
            self.active_mode = None
            self.hover = None
            self.t = 0.0
            self.win_progress = 1.0

            self._style()
            self._layout()
            self.redraw()
            self.refresh()
            root.after(30, self.poll)
            root.after(40, self.animate)

        # ------------------------------------------------------------------ izskats
        def _style(self):
            st = ttk.Style(self.root)
            try:
                st.theme_use("clam")
            except tk.TclError:
                pass
            st.configure("Dark.TCombobox", fieldbackground=INPUT, background=INPUT, foreground=TEXT,
                         arrowcolor=MUTED, bordercolor=BORDER, lightcolor=INPUT, darkcolor=INPUT,
                         selectbackground=INPUT, selectforeground=TEXT, padding=6)
            st.map("Dark.TCombobox",
                   fieldbackground=[("readonly", INPUT), ("disabled", CARD)],
                   foreground=[("disabled", MUTED), ("readonly", TEXT)],
                   arrowcolor=[("disabled", BORDER)],
                   selectbackground=[("readonly", INPUT)], selectforeground=[("readonly", TEXT)])
            self.root.option_add("*TCombobox*Listbox.background", INPUT)
            self.root.option_add("*TCombobox*Listbox.foreground", TEXT)
            self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
            self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
            self.root.option_add("*TCombobox*Listbox.font", self.F["body"])

        def card(self, parent, title):
            outer = tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
            outer.pack(fill="x", pady=(0, 8))
            inner = tk.Frame(outer, bg=CARD, padx=14, pady=10)
            inner.pack(fill="x")
            tk.Label(inner, text=title.upper(), bg=CARD, fg=MUTED, font=self.F["h"]).pack(anchor="w")
            return inner

        def _layout(self):
            F = self.F
            main = tk.Frame(self.root, bg=BG, padx=20, pady=18)
            main.pack(fill="both", expand=True)

            # --- kreisā puse: virsraksts + laukums ---
            left = tk.Frame(main, bg=BG)
            left.pack(side="left", anchor="n")
            head = tk.Frame(left, bg=BG)
            head.pack(fill="x", pady=(0, 10))
            tk.Label(head, text="Gomoku", bg=BG, fg=TEXT, font=F["title"]).pack(side="left")
            tk.Label(head, text="  5 pēc kārtas · Swap2", bg=BG, fg=MUTED, font=F["body"]).pack(
                side="left", pady=(6, 0))

            self.canvas = tk.Canvas(left, width=SIZE, height=SIZE, bg=BG, highlightthickness=0)
            self.canvas.pack()
            self.canvas.bind("<Button-1>", self.on_click)
            self.canvas.bind("<Motion>", self.on_motion)
            self.canvas.bind("<Leave>", lambda e: self.set_hover(None))

            # --- labā puse: vadības panelis ---
            right = tk.Frame(main, bg=BG, width=360)
            right.pack(side="left", fill="y", padx=(20, 0), anchor="n")

            # Statuss
            c = self.card(right, "Spēle")
            self.status = tk.Label(c, text="", bg=CARD, fg=TEXT, font=F["status"], anchor="w",
                                   justify="left", wraplength=320)
            self.status.pack(fill="x", pady=(6, 4))
            self.think_bar = Bar(c, 320)
            self.think_bar.pack(anchor="w", pady=(0, 8))
            chips = tk.Frame(c, bg=CARD)
            chips.pack(fill="x")
            self.chip_x = tk.Label(chips, text="", bg=INPUT, fg=X_C, font=F["btn"], padx=10, pady=4)
            self.chip_o = tk.Label(chips, text="", bg=INPUT, fg=O_C, font=F["btn"], padx=10, pady=4)
            self.chip_x.pack(side="left")
            self.chip_o.pack(side="left", padx=8)
            self.timing = tk.Label(c, text="", bg=CARD, fg=MUTED, font=F["small"], anchor="w")
            self.timing.pack(fill="x", pady=(8, 0))
            self.actions = tk.Frame(c, bg=CARD)
            self.actions.pack(fill="x", pady=(10, 0))
            tools = tk.Frame(c, bg=CARD)
            tools.pack(fill="x", pady=(10, 0))
            self.undo_btn = RoundButton(tools, "↶  Atsaukt", self.undo, "secondary", font=F["btn"])
            self.undo_btn.pack(side="left")
            self.again_btn = RoundButton(tools, "↻  Vēlreiz", self.again, "secondary", font=F["btn"])
            self.again_btn.pack(side="left", padx=8)
            self.num_toggle = Toggle(tools, command=self.redraw)
            self.num_toggle.pack(side="right")
            tk.Label(tools, text="Numuri", bg=CARD, fg=MUTED, font=F["small"]).pack(side="right", padx=6)

            # Režīms
            c = self.card(right, "Jauna spēle")
            grid = tk.Frame(c, bg=CARD)
            grid.pack(fill="x", pady=(8, 0))
            self.mode_buttons = {}
            modes = (
                ("swap_me", "Swap2 · es sāku", lambda: self.start({1: HUMAN, 2: BOT}, mode="swap_me")),
                ("swap_bot", "Swap2 · bots sāk", lambda: self.start({1: BOT, 2: HUMAN}, mode="swap_bot")),
                ("bvb", "Bots pret botu", lambda: self.start({1: BOT, 2: BOT}, mode="bvb")),
                ("classic", "Bez Swap2 · es X",
                 lambda: self.start({1: HUMAN, 2: BOT}, swap2=False, mode="classic")),
            )
            for i, (key, text, cmd) in enumerate(modes):
                b = RoundButton(grid, text, cmd, "secondary", width=157, font=F["btn"])
                b.grid(row=i // 2, column=i % 2, padx=(0 if i % 2 == 0 else 6, 0), pady=3)
                self.mode_buttons[key] = b

            # Spēlētāji
            c = self.card(right, "Boti")
            for label, attr, idx in (("Bots 1  ·  pretinieks cilvēka spēlē", "bot1", 0),
                                     ("Bots 2  ·  tikai bots pret botu / sērija", "bot2", 1)):
                tk.Label(c, text=label, bg=CARD, fg=MUTED, font=F["small"]).pack(anchor="w", pady=(8, 2))
                cb = ttk.Combobox(c, values=self.names, state="readonly", style="Dark.TCombobox",
                                  font=F["body"], width=36)
                cb.current(min(idx, len(self.names) - 1))
                cb.pack(fill="x")
                setattr(self, attr, cb)

            # Sērija
            c = self.card(right, "Sērija · Bots 1 pret Bots 2")
            row = tk.Frame(c, bg=CARD)
            row.pack(fill="x", pady=(8, 0))
            RoundButton(row, "−", lambda: self.step_series(-2), "secondary", width=34,
                        font=F["btn"]).pack(side="left")
            self.series_n_label = tk.Label(row, text="10", bg=CARD, fg=TEXT, font=F["btn"], width=4)
            self.series_n_label.pack(side="left")
            RoundButton(row, "+", lambda: self.step_series(2), "secondary", width=34,
                        font=F["btn"]).pack(side="left")
            tk.Label(row, text="partijas", bg=CARD, fg=MUTED, font=F["small"]).pack(side="left", padx=6)
            self.stop_btn = RoundButton(row, "Apturēt", self.stop_series, "danger", font=F["btn"])
            self.stop_btn.pack(side="right")
            RoundButton(row, "Sākt", self.start_series, "primary", font=F["btn"]).pack(side="right", padx=6)

            score = tk.Frame(c, bg=CARD)
            score.pack(fill="x", pady=(12, 0))
            self.score_l = tk.Label(score, text="0", bg=CARD, fg=TEXT, font=F["score"])
            self.score_l.pack(side="left")
            tk.Label(score, text=" : ", bg=CARD, fg=MUTED, font=F["score"]).pack(side="left")
            self.score_r = tk.Label(score, text="0", bg=CARD, fg=TEXT, font=F["score"])
            self.score_r.pack(side="left")
            self.score_info = tk.Label(score, text="", bg=CARD, fg=MUTED, font=F["small"],
                                       justify="left", anchor="w")
            self.score_info.pack(side="left", padx=12)
            self.series_bar = Bar(c, 320, 6)
            self.series_bar.pack(anchor="w", pady=(8, 0))
            self.update_series()

            # Gājienu vēsture (zem laukuma)
            spacer = tk.Frame(left, bg=BG, height=12)
            spacer.pack(fill="x")
            c = self.card(left, "Gājieni")
            self.moves_box = tk.Text(c, height=3, width=1, bg=CARD, fg=MUTED, bd=0,
                                     highlightthickness=0, font=F["mono"], wrap="word",
                                     state="disabled", cursor="arrow")
            self.moves_box.pack(fill="x", pady=(6, 0))

        # ------------------------------------------------------------------ spēles vadība
        def start(self, kinds, swap2=True, series_game=False, mode=None):
            if not series_game:
                self.series = None
                self.update_series()
            self.game_id += 1
            self.thinking = False
            self.win_progress = 1.0
            self.last_mode = (kinds, swap2, mode)
            self.active_mode = mode if not series_game else None
            b1 = self.bots[self.bot1.get()]
            b2 = self.bots[self.bot2.get()]
            if kinds[1] == HUMAN:
                bots = {1: None, 2: b1}
            elif kinds[2] == HUMAN:
                bots = {1: b1, 2: None}
            elif series_game and self.series["game"] % 2 == 1:
                bots = {1: b2, 2: b1}              # sērijā sācējs mainās
            else:
                bots = {1: b1, 2: b2}
            self.session = Session(kinds, bots, swap2=swap2)
            human = HUMAN in kinds.values()
            self.bot2.config(state="disabled" if (human or series_game) else "readonly")
            self.bot1.config(state="disabled" if series_game else "readonly")
            self.refresh()

        def step_series(self, d):
            if self.series:
                return
            self.series_count = max(2, min(100, self.series_count + d))
            self.series_n_label.config(text=str(self.series_count))

        def start_series(self):
            self.series = {"total": self.series_count, "game": 0, "w1": 0, "w2": 0, "draw": 0,
                           "n1": self.bot1.get(), "n2": self.bot2.get(), "stopped": False}
            self.update_series()
            self.start({1: BOT, 2: BOT}, series_game=True)

        def stop_series(self):
            if self.series and self.series["game"] < self.series["total"]:
                self.series["total"] = self.series["game"] + 1
                self.series["stopped"] = True
                self.update_series()

        def series_game_over(self):
            sr = self.series
            s = self.session
            first_is_b1 = sr["game"] % 2 == 0
            if s.winner == 0:
                sr["draw"] += 1
            elif s.winner is not None:
                sr["w1" if (s.winner == 1) == first_is_b1 else "w2"] += 1
            sr["game"] += 1
            self.update_series()
            if sr["game"] < sr["total"]:
                gid = self.game_id
                self.root.after(900, lambda: self.next_series_game(gid))
            else:
                self.bot1.config(state="readonly")
                self.bot2.config(state="readonly")

        def next_series_game(self, gid):
            if self.series and gid == self.game_id:
                self.start({1: BOT, 2: BOT}, series_game=True)

        def update_series(self):
            sr = self.series
            if not sr:
                self.score_l.config(text="0", fg=TEXT)
                self.score_r.config(text="0", fg=TEXT)
                self.score_info.config(text="Izvēlies botus un spied Sākt")
                self.series_bar.show(0.0)
                self.stop_btn.set_enabled(False)
                return
            short = lambda n: n if len(n) <= 26 else n[:25] + "…"
            lead = sr["w1"] - sr["w2"]
            self.score_l.config(text=str(sr["w1"]), fg="#4ade80" if lead > 0 else TEXT)
            self.score_r.config(text=str(sr["w2"]), fg="#4ade80" if lead < 0 else TEXT)
            state = "apturēta" if sr["stopped"] else (
                "pabeigta" if sr["game"] >= sr["total"] else f"partija {sr['game'] + 1}/{sr['total']}")
            self.score_info.config(text=f"{short(sr['n1'])}\nvs {short(sr['n2'])}\n"
                                        f"neizšķirti {sr['draw']}  ·  {state}")
            self.series_bar.show(sr["game"] / max(1, sr["total"]))
            self.stop_btn.set_enabled(sr["game"] < sr["total"] and not sr["stopped"])

        # --- bota darbs fona pavedienā ---
        def maybe_run_bot(self):
            s = self.session
            if s is None or self.thinking:
                return
            job = s.bot_job()
            if job is None:
                return
            fn, args = job
            gid = self.game_id
            self.thinking = True
            self.set_hover(None)
            delay = 0.25 if (s.kinds[1] == s.kinds[2] == BOT and not self.series) else 0.0

            def worker():
                if delay:
                    time.sleep(delay)
                t0 = time.perf_counter()
                try:
                    res, err = fn(*args), None
                except Exception as exc:              # bota kļūda nedrīkst nogāzt GUI
                    res, err = None, exc
                self.results.put((gid, res, time.perf_counter() - t0, err))

            threading.Thread(target=worker, daemon=True).start()

        def poll(self):
            try:
                while True:
                    gid, res, elapsed, err = self.results.get_nowait()
                    if gid != self.game_id or self.session is None:
                        continue                      # vecas partijas atbilde
                    self.thinking = False
                    was_over = self.session.phase == "over"
                    self.session.bot_result(res, elapsed, err)
                    self.after_change(was_over)
            except queue.Empty:
                pass
            self.maybe_run_bot()
            self.root.after(30, self.poll)

        def after_change(self, was_over=False):
            s = self.session
            if s.phase == "over" and not was_over:
                if s.win:
                    self.win_progress = 0.0
                if self.series:
                    self.series_game_over()
                else:
                    self.bot1.config(state="readonly")
                    self.bot2.config(state="readonly")
            self.refresh()

        # --- ievade ---
        def human_symbol(self):
            s = self.session
            if s is None or self.thinking:
                return None
            if s.phase == "place" and s.to_place:
                return s.to_place[0]
            if s.phase == "play" and s.colors and s.kinds[s.player_of(s.to_move)] == HUMAN:
                return s.to_move
            return None

        def cell_at(self, x, y):
            c = int((x - PAD) // CELL)
            r = int((y - PAD) // CELL)
            return (r, c) if 0 <= r < N and 0 <= c < N else None

        def on_motion(self, e):
            cell = self.cell_at(e.x, e.y)
            if cell and self.human_symbol() and self.session.board[cell[0]][cell[1]] == EMPTY:
                self.set_hover(cell)
            else:
                self.set_hover(None)

        def set_hover(self, cell):
            if cell != self.hover:
                self.hover = cell
                self.draw_ghost()

        def on_click(self, e):
            cell = self.cell_at(e.x, e.y)
            s = self.session
            if cell is None or s is None or self.thinking:
                return
            was_over = s.phase == "over"
            if s.human_click(*cell):
                self.hover = None
                self.after_change(was_over)

        def choose(self, value):
            if self.session is not None and not self.thinking:
                self.session.human_choice(value)
                self.refresh()

        def undo(self):
            if self.session is not None and not self.thinking and self.session.undo():
                self.win_progress = 1.0
                self.bot2.config(state="disabled")
                self.refresh()

        def again(self):
            if self.last_mode:
                kinds, swap2, mode = self.last_mode
                self.start(dict(kinds), swap2=swap2, mode=mode)

        # ------------------------------------------------------------------ attēlošana
        def refresh(self):
            s = self.session
            F = self.F
            for key, b in self.mode_buttons.items():
                b.set_kind("primary" if key == self.active_mode else "secondary")
            if s is None:
                self.status.config(text="Izvēlies spēles režīmu")
                self.chip_x.config(text="✕  —")
                self.chip_o.config(text="◯  —")
                self.timing.config(text="")
                self.undo_btn.set_enabled(False)
                self.again_btn.set_enabled(False)
                self.think_bar.clear()
                return
            self.status.config(text=s.message, fg=WIN_C if s.phase == "over" and s.win else TEXT)
            if s.colors:
                self.chip_x.config(text=f"✕  {s.name(s.colors[X])}")
                self.chip_o.config(text=f"◯  {s.name(s.colors[O])}")
            else:
                self.chip_x.config(text="✕  ?")
                self.chip_o.config(text="◯  ?")
            stt = s.time_stats()
            if stt:
                avg, mx, cnt = stt
                warn = "   ⚠ pārsniedz 1 s!" if mx > 1.0 else ""
                self.timing.config(text=f"Bota laiks · vid. {avg:.2f} s · max {mx:.2f} s · "
                                        f"{cnt} gāj.{warn}", fg=DANGER if warn else MUTED)
            else:
                self.timing.config(text="")
            for w in self.actions.winfo_children():
                w.destroy()
            if s.phase == "choose":
                for i, (text, value) in enumerate(s.choices):
                    RoundButton(self.actions, text, lambda v=value: self.choose(v), "primary",
                                font=F["btn"]).pack(side="left", padx=(0, 6))
            self.undo_btn.set_enabled(s.can_undo() and not self.thinking)
            self.again_btn.set_enabled(self.last_mode is not None and not self.series)
            self.update_moves()
            self.redraw()

        def update_moves(self):
            s = self.session
            order = sorted(s.numbers.items(), key=lambda kv: kv[1])
            parts = []
            for (r, c), n in order:
                tag = "*" if (r, c) in s.opening else ""
                parts.append(f"{n}.{s.board[r][c]}{tag}({r},{c})")
            box = self.moves_box
            box.config(state="normal")
            box.delete("1.0", "end")
            box.insert("end", "  ".join(parts) if parts else "—")
            if s.opening:
                box.insert("end", "\n* atklātnes figūra")
            box.see("end")
            box.config(state="disabled")

        def cell_center(self, r, c):
            return PAD + c * CELL + CELL / 2, PAD + r * CELL + CELL / 2

        def draw_x(self, cx, cy, color, glow, w=4, size=0.27):
            cv = self.canvas
            d = CELL * size
            for (x0, y0, x1, y1) in ((cx - d, cy - d, cx + d, cy + d), (cx - d, cy + d, cx + d, cy - d)):
                if glow:
                    cv.create_line(x0, y0, x1, y1, fill=glow, width=w + 6, capstyle="round", tags="pieces")
                cv.create_line(x0, y0, x1, y1, fill=color, width=w, capstyle="round", tags="pieces")

        def draw_o(self, cx, cy, color, glow, w=4, size=0.29):
            cv = self.canvas
            d = CELL * size
            if glow:
                cv.create_oval(cx - d, cy - d, cx + d, cy + d, outline=glow, width=w + 6, tags="pieces")
            cv.create_oval(cx - d, cy - d, cx + d, cy + d, outline=color, width=w, tags="pieces")

        def redraw(self):
            cv = self.canvas
            cv.delete("all")
            rounded(cv, 4, 4, SIZE - 4, SIZE - 4, 22, fill=BOARD, outline=BORDER)
            end = PAD + CELL * N
            for i in range(N + 1):
                p = PAD + i * CELL
                cv.create_line(p, PAD, p, end, fill=GRIDC)
                cv.create_line(PAD, p, end, p, fill=GRIDC)
            for i in range(N):
                m = PAD + i * CELL + CELL / 2
                cv.create_text(m, PAD / 2 + 2, text=str(i), fill=MUTED, font=self.F["coord"])
                cv.create_text(PAD / 2 + 2, m, text=str(i), fill=MUTED, font=self.F["coord"])
            for r, c in ((3, 3), (3, 11), (7, 7), (11, 3), (11, 11)):
                x, y = self.cell_center(r, c)
                cv.create_oval(x - 3, y - 3, x + 3, y + 3, fill=HOSHI, outline="")
            s = self.session
            if s is None:
                return
            for r, c in s.opening:
                x0, y0 = PAD + c * CELL, PAD + r * CELL
                cv.create_rectangle(x0 + 1, y0 + 1, x0 + CELL - 1, y0 + CELL - 1, fill=OPEN_C, outline="")
                cv.create_polygon(x0 + 2, y0 + 2, x0 + 11, y0 + 2, x0 + 2, y0 + 11, fill=ACCENT, outline="")
            numbers = self.num_toggle.get()
            win = set(s.win or ())
            for r in range(N):
                for c in range(N):
                    v = s.board[r][c]
                    if v == EMPTY:
                        continue
                    cx, cy = self.cell_center(r, c)
                    w = 5 if (r, c) in win else 4
                    if v == X:
                        col = X_DIM if numbers else (WIN_C if (r, c) in win else X_C)
                        self.draw_x(cx, cy, col, None if numbers else X_GLOW, w)
                    else:
                        col = O_DIM if numbers else (WIN_C if (r, c) in win else O_C)
                        self.draw_o(cx, cy, col, None if numbers else O_GLOW, w)
                    if numbers and (r, c) in s.numbers:
                        cv.create_text(cx, cy, text=str(s.numbers[(r, c)]), fill=TEXT,
                                       font=self.F["num"], tags="nums")
            self.draw_pulse()
            self.draw_winline()
            self.draw_ghost()

        def draw_ghost(self):
            cv = self.canvas
            cv.delete("ghost")
            sym = self.human_symbol()
            if not self.hover or not sym:
                return
            r, c = self.hover
            if self.session.board[r][c] != EMPTY:
                return
            cx, cy = self.cell_center(r, c)
            d = CELL * 0.28
            col = X_DIM if sym == X else O_DIM
            if sym == X:
                cv.create_line(cx - d, cy - d, cx + d, cy + d, fill=col, width=3, capstyle="round", tags="ghost")
                cv.create_line(cx - d, cy + d, cx + d, cy - d, fill=col, width=3, capstyle="round", tags="ghost")
            else:
                cv.create_oval(cx - d, cy - d, cx + d, cy + d, outline=col, width=3, tags="ghost")

        def draw_pulse(self):
            cv = self.canvas
            cv.delete("pulse")
            s = self.session
            if s is None or not s.last or s.phase == "over":
                return
            cx, cy = self.cell_center(*s.last)
            k = CELL / 2 - 2 + 2 * math.sin(self.t * 4)
            cv.create_oval(cx - k, cy - k, cx + k, cy + k, outline=ACCENT, width=2, tags="pulse")

        def draw_winline(self):
            cv = self.canvas
            cv.delete("winline")
            s = self.session
            if s is None or not s.win:
                return
            (r1, c1), (r2, c2) = s.win[0], s.win[-1]
            x1, y1 = self.cell_center(r1, c1)
            x2, y2 = self.cell_center(r2, c2)
            p = self.win_progress
            xe, ye = x1 + (x2 - x1) * p, y1 + (y2 - y1) * p
            numbers = self.num_toggle.get()
            if not numbers:
                cv.create_line(x1, y1, xe, ye, fill=blend(WIN_C, BOARD, 0.6), width=12,
                               capstyle="round", tags="winline")
            cv.create_line(x1, y1, xe, ye, fill=WIN_C, width=2 if numbers else 4,
                           capstyle="round", tags="winline")
            cv.tag_raise("nums")

        def animate(self):
            self.t += 0.04
            if self.thinking:
                self.think_bar.show(None, self.t * 0.9)
            elif self.think_bar.find_all():
                self.think_bar.clear()
            s = self.session
            if s is not None:
                if s.last and s.phase != "over":
                    self.draw_pulse()
                if s.win and self.win_progress < 1.0:
                    self.win_progress = min(1.0, self.win_progress + 0.08)
                    self.draw_winline()
            self.root.after(40, self.animate)

    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    run_app()
