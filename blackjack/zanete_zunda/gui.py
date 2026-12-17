
# QUEEN Z Blackjack GUI
# Autore: Zanete Zunda

import tkinter as tk
import random
import time

from bot import (
    BOT_NAME,
    place_bet,
    decide_action,
    hand_value,
    card_value
)


# Krasu palete
BG = "#FFF0F5"
WHITE = "#FFFFFF"
LIGHT = "#FCE4EE"
PINK = "#D85A94"
DARK = "#B83E77"
TEXT = "#87345D"


def value(hand):
    return hand_value(hand)[0]


class BlackjackGame:

    def __init__(self, root):

        self.root = root
        self.root.title("QUEEN Z ♡ | Blackjack")
        self.root.geometry("800x750")
        self.root.configure(bg=BG)

        self.job = None

        self.create_interface()
        self.reset()


    def label(self, parent, text, size, bg=BG):

        return tk.Label(
            parent,
            text=text,
            font=("Arial", size, "bold"),
            bg=bg,
            fg=DARK,
            wraplength=740
        )


    def create_interface(self):

        self.label(
            self.root, "♛ QUEEN Z", 36
        ).pack(pady=(15, 0))

        self.label(
            self.root, "B L A C K J A C K", 13
        ).pack(pady=(0, 15))

        # Zetonus, likmi un partiju skaitu
        stats_frame = tk.Frame(self.root, bg=BG)
        stats_frame.pack(pady=5)

        self.bank_label = self.stat_card(
            stats_frame, "ŽETONI", 0
        )

        self.bet_label = self.stat_card(
            stats_frame, "LIKME", 1
        )

        self.round_label = self.stat_card(
            stats_frame, "PARTIJA", 2
        )

        # Speles galds
        self.table = tk.Frame(
            self.root,
            bg=LIGHT
        )

        self.table.pack(
            fill="both",
            expand=True,
            padx=30,
            pady=15
        )

        self.label(
            self.table, "DĪLERIS", 15, LIGHT
        ).pack(pady=(12, 5))

        self.dealer_frame = tk.Frame(
            self.table, bg=LIGHT
        )
        self.dealer_frame.pack()

        self.dealer_points = self.label(
            self.table, "", 12, LIGHT
        )
        self.dealer_points.pack(pady=5)

        tk.Frame(
            self.table,
            bg=PINK,
            height=1
        ).pack(fill="x", padx=35, pady=10)

        self.label(
            self.table, BOT_NAME, 15, LIGHT
        ).pack(pady=5)

        self.player_frame = tk.Frame(
            self.table, bg=LIGHT
        )
        self.player_frame.pack(pady=5)

        self.status = self.label(
            self.root, "", 14
        )
        self.status.pack(pady=5)

        self.score = self.label(
            self.root, "", 11
        )
        self.score.pack(pady=5)

        self.info = self.label(
            self.root, "", 10
        )
        self.info.pack()

        # Vadibas pogas
        buttons = tk.Frame(self.root, bg=BG)
        buttons.pack(pady=12)

        controls = [
            ("Nākamā partija", self.next_round),
            ("Auto × 100", self.auto),
            ("Apturēt", self.stop),
            ("Jauna spēle", self.reset)
        ]

        for name, command in controls:

            tk.Button(
                buttons,
                text=name,
                command=command,
                font=("Arial", 12, "bold"),
                bg=WHITE,
                fg=DARK,
                activebackground=LIGHT,
                relief="flat",
                padx=12,
                pady=8,
                cursor="hand2"
            ).pack(side="left", padx=4)

        tk.Label(
            self.root,
            text="Designed by Žanete Zunda ♡",
            font=("Arial", 10, "italic"),
            bg=BG,
            fg=TEXT
        ).pack(pady=(0, 10))


    def stat_card(self, parent, name, column):

        frame = tk.Frame(
            parent,
            bg=WHITE,
            width=210,
            height=75
        )

        frame.grid(
            row=0,
            column=column,
            padx=6
        )

        frame.pack_propagate(False)

        self.label(
            frame, name, 10, WHITE
        ).pack(pady=(8, 0))

        result = self.label(
            frame, "0", 23, WHITE
        )
        result.pack()

        return result


    # Cetru kavu izveide
    def shuffle(self):

        self.shoe = [
            rank + suit
            for _ in range(4)
            for rank in "23456789TJQKA"
            for suit in "HDCS"
        ]

        random.shuffle(self.shoe)
        self.history = []


    def draw(self, visible=True):

        card = self.shoe.pop()

        if visible:
            self.history.append(card)

        return card


    # Automatiskas speles apturesana
    def stop(self):

        if self.job is not None:

            self.root.after_cancel(self.job)
            self.job = None


    # Jauna spele
    def reset(self):

        self.stop()

        self.bank = 1000
        self.round = 0
        self.bet = 0

        self.wins = 0
        self.losses = 0
        self.pushes = 0
        self.blackjacks = 0
        self.errors = 0
        self.max_time = 0

        self.shuffle()

        self.render(
            [], [], "Gatava spēlei! ♡"
        )


    # Karsu dizains
    def draw_cards(self, frame, hand):

        suits = {
            "H": "♥",
            "D": "♦",
            "C": "♣",
            "S": "♠"
        }

        for card in hand:

            rank = card[:-1].replace("T", "10")
            suit = suits[card[-1]]

            color = (
                DARK if card[-1] in "HD"
                else "#252525"
            )

            canvas = tk.Canvas(
                frame,
                width=60,
                height=85,
                bg=LIGHT,
                highlightthickness=0
            )

            canvas.pack(side="left", padx=3)

            canvas.create_rectangle(
                2, 2, 58, 83,
                fill=WHITE,
                outline=PINK,
                width=1
            )

            canvas.create_text(
                13, 14,
                text=rank,
                fill=color,
                font=("Arial", 13, "bold")
            )

            canvas.create_text(
                30, 45,
                text=suit,
                fill=color,
                font=("Arial", 29)
            )

            canvas.create_text(
                47, 72,
                text=rank,
                fill=color,
                font=("Arial", 13, "bold")
            )


    # Bota izpildes laika kontrole
    def bot_call(self, function, fallback, *args):

        start = time.perf_counter()

        try:
            result = function(*args)
        except Exception:
            self.errors += 1
            return fallback

        elapsed = time.perf_counter() - start

        self.max_time = max(
            self.max_time, elapsed
        )

        if elapsed > 0.5:
            self.errors += 1
            return fallback

        return result


    # Grafiska interfeisa atjaunosana
    def render(self, dealer, hands, message):

        for frame in (
            self.dealer_frame,
            self.player_frame
        ):

            for widget in frame.winfo_children():
                widget.destroy()

        self.draw_cards(
            self.dealer_frame, dealer
        )

        self.dealer_points.config(
            text=f"{value(dealer)} punkti"
            if dealer else ""
        )

        for hand in hands:

            row = tk.Frame(
                self.player_frame, bg=LIGHT
            )

            row.pack(pady=3)

            self.draw_cards(row, hand)

            self.label(
                row,
                f"{value(hand)} p.",
                12,
                LIGHT
            ).pack(side="left", padx=6)

        self.bank_label.config(
            text=f"{self.bank:g}"
        )

        self.bet_label.config(
            text=str(self.bet)
        )

        self.round_label.config(
            text=f"{self.round}/100"
        )

        self.status.config(text=message)

        self.score.config(
            text=f"Uzvaras: {self.wins}   |   "
                 f"Zaudējumi: {self.losses}   |   "
                 f"Push: {self.pushes}   |   "
                 f"Blackjack: {self.blackjacks}"
        )

        self.info.config(
            text=f"Atlikušās kārtis: {len(self.shoe)}"
                 f"   |   Max. laiks: "
                 f"{self.max_time * 1000:.3f} ms"
                 f"   |   Kļūdas: {self.errors}"
        )


    # Vienas partijas izspele
    def next_round(self):

        if self.round >= 100 or self.bank < 10:
            return False

        # Parmaisina pec 75% karsu izspeles
        if len(self.shoe) <= 52:
            self.shuffle()

        self.round += 1

        bet = self.bot_call(
            place_bet,
            10,
            int(self.bank),
            self.history[:],
            len(self.shoe) / 52
        )

        if type(bet) is not int:
            self.errors += 1
            bet = 10

        self.bet = max(
            10,
            min(200, int(self.bank), bet)
        )

        self.bank -= self.bet

        # Karsu izdalisana
        hand = [self.draw()]
        dealer = [self.draw()]

        hand.append(self.draw())
        dealer.append(self.draw(False))

        natural = value(hand) == 21
        dealer_natural = value(dealer) == 21

        hands = [hand]
        bets = [self.bet]

        actions = []
        split = False

        if not natural and not dealer_natural:

            i = 0

            while i < len(hands):

                h = hands[i]

                while value(h) < 21:

                    can_double = (
                        len(h) == 2
                        and self.bank >= bets[i]
                    )

                    can_split = (
                        not split
                        and len(h) == 2
                        and card_value(h[0])
                        == card_value(h[1])
                        and self.bank >= bets[i]
                    )

                    action = self.bot_call(
                        decide_action,
                        "STAND",
                        h[:],
                        dealer[0],
                        self.history[:],
                        can_double,
                        can_split
                    )

                    legal = ["HIT", "STAND"]

                    if can_double:
                        legal.append("DOUBLE")

                    if can_split:
                        legal.append("SPLIT")

                    if action not in legal:
                        self.errors += 1
                        action = "STAND"

                    # SPLIT
                    if action == "SPLIT":

                        split = True
                        aces = h[0][:-1] == "A"

                        self.bank -= bets[i]

                        hands = [
                            [h[0], self.draw()],
                            [h[1], self.draw()]
                        ]

                        bets = [
                            self.bet,
                            self.bet
                        ]

                        h = hands[0]

                        actions.append("SPLIT")

                        if aces:
                            i = len(hands)
                            break

                        continue

                    # HIT
                    if action == "HIT":

                        h.append(self.draw())
                        actions.append("HIT")

                    # DOUBLE
                    elif action == "DOUBLE":

                        self.bank -= bets[i]
                        bets[i] *= 2

                        h.append(self.draw())

                        actions.append("DOUBLE")
                        break

                    # STAND
                    else:

                        actions.append("STAND")
                        break

                i += 1

        # Dilera aizklatas karts atklasana
        self.history.append(dealer[1])

        # Dileris apstajas pie 17
        if (
            not dealer_natural
            and not natural
            and any(value(h) <= 21 for h in hands)
        ):

            while value(dealer) < 17:
                dealer.append(self.draw())

        results = []

        # Rezultatu aprekinasana
        for h, bet in zip(hands, bets):

            player_total = value(h)
            dealer_total = value(dealer)

            if natural and dealer_natural:

                result = "Push"
                payout = bet

            elif dealer_natural or player_total > 21:

                result = "Zaudējums"
                payout = 0

            elif natural:

                result = "BLACKJACK ♡"
                payout = bet * 2.5
                self.blackjacks += 1

            elif (
                dealer_total > 21
                or player_total > dealer_total
            ):

                result = "Uzvara ♡"
                payout = bet * 2

            elif player_total == dealer_total:

                result = "Push"
                payout = bet

            else:

                result = "Zaudējums"
                payout = 0

            self.bank += payout

            results.append(result)

            if result == "Push":
                self.pushes += 1

            elif payout == 0:
                self.losses += 1

            else:
                self.wins += 1

        message = " / ".join(results)

        if actions:

            message += " | " + ", ".join(actions)

        if self.round >= 100 or self.bank < 10:

            message += (
                f" | Turnīrs beidzies! "
                f"Žetoni: {self.bank:g}"
            )

        self.render(
            dealer,
            hands,
            message
        )

        return (
            self.round < 100
            and self.bank >= 10
        )


    # Automatiska 100 partiju izspele
    def auto(self):

        self.stop()

        def step():

            self.job = None

            if self.next_round():

                self.job = self.root.after(
                    350,
                    step
                )

        step()


# Programmas palaisana
if __name__ == "__main__":

    root = tk.Tk()

    game = BlackjackGame(root)

    root.mainloop()
