
# Blackjack botu turnirs
# Autore: Zanete Zunda

BOT_NAME: str = "QUEEN Z Blackjack"

MIN_BET = 10
MAX_BET = 200
INITIAL_DECKS = 4


def card_value(card):
    rank = card[:-1]

    if rank == "A":
        return 11

    if rank in ("T", "J", "Q", "K"):
        return 10

    return int(rank)


def hand_value(hand):
    total = sum(card_value(card) for card in hand)
    aces = sum(card[:-1] == "A" for card in hand)

    while total > 21 and aces > 0:
        total -= 10
        aces -= 1

    return total, aces > 0


# Hi-Lo karsu skaitisana
def running_count(history):
    count = 0

    for card in history:
        value = card_value(card)

        if 2 <= value <= 6:
            count += 1
        elif value >= 10:
            count -= 1

    return count


def true_count(history, decks_remaining):
    return running_count(history) / max(
        0.25, decks_remaining
    )


# Likmes izvele
def place_bet(
    bankroll: int,
    history: list[str],
    decks_remaining: float
) -> int:

    count = true_count(history, decks_remaining)

    if count < 1:
        bet = 10
    elif count < 2:
        bet = 20
    elif count < 3:
        bet = 40
    elif count < 4:
        bet = 80
    elif count < 5:
        bet = 120
    elif count < 6:
        bet = 160
    else:
        bet = 200

    if bankroll < 200:
        risk_limit = max(10, int(bankroll * 0.05))
    elif bankroll < 500:
        risk_limit = max(10, int(bankroll * 0.10))
    else:
        risk_limit = max(10, int(bankroll * 0.15))

    return int(max(
        MIN_BET,
        min(bet, risk_limit, MAX_BET, bankroll)
    ))


# Paru dalisanas strategija
def split_strategy(hand, dealer):
    value = card_value(hand[0])

    if value in (11, 8):
        return True

    if value in (10, 5):
        return False

    if value == 9:
        return dealer in (2, 3, 4, 5, 6, 8, 9)

    if value == 7:
        return 2 <= dealer <= 7

    if value == 6:
        return 2 <= dealer <= 6

    if value == 4:
        return dealer in (5, 6)

    if value in (2, 3):
        return 2 <= dealer <= 7

    return False


# Soft hand strategija
def soft_strategy(total, dealer, can_double):

    if total >= 19:
        return "STAND"

    if total == 18:

        if dealer in (3, 4, 5, 6):
            return "DOUBLE" if can_double else "STAND"

        if dealer in (2, 7, 8):
            return "STAND"

        return "HIT"

    if total == 17:
        if dealer in (3, 4, 5, 6) and can_double:
            return "DOUBLE"

    if total in (15, 16):
        if dealer in (4, 5, 6) and can_double:
            return "DOUBLE"

    if total in (13, 14):
        if dealer in (5, 6) and can_double:
            return "DOUBLE"

    return "HIT"


# Hard hand strategija
def hard_strategy(total, dealer, can_double):

    if total >= 17:
        return "STAND"

    if 13 <= total <= 16:
        return "STAND" if 2 <= dealer <= 6 else "HIT"

    if total == 12:
        return "STAND" if dealer in (4, 5, 6) else "HIT"

    if total == 11:
        if can_double and dealer != 11:
            return "DOUBLE"

    if total == 10:
        if can_double and 2 <= dealer <= 9:
            return "DOUBLE"

    if total == 9:
        if can_double and 3 <= dealer <= 6:
            return "DOUBLE"

    return "HIT"


# Galvena lemumu pienemsanas funkcija
def decide_action(
    hand: list[str],
    dealer_upcard: str,
    history: list[str],
    can_double: bool,
    can_split: bool
) -> str:

    total, soft = hand_value(hand)
    dealer = card_value(dealer_upcard)

    if total >= 21:
        return "STAND"

    can_double = can_double and len(hand) == 2

    can_split = (
        can_split
        and len(hand) == 2
        and card_value(hand[0]) == card_value(hand[1])
    )

    if can_split and split_strategy(hand, dealer):
        return "SPLIT"

    if soft:
        return soft_strategy(total, dealer, can_double)

    action = hard_strategy(total, dealer, can_double)

    decks_remaining = max(
        0.25,
        INITIAL_DECKS - len(history) / 52
    )

    count = true_count(history, decks_remaining)

    if total == 16 and dealer == 10:
        return "STAND" if count >= 0 else "HIT"

    if total == 15 and dealer == 10 and count >= 4:
        return "STAND"

    if total == 12 and dealer == 3 and count >= 2:
        return "STAND"

    if total == 12 and dealer == 2 and count >= 3:
        return "STAND"

    if can_double:

        if total == 11 and dealer == 11 and count >= 1:
            return "DOUBLE"

        if total == 10 and dealer == 10 and count >= 4:
            return "DOUBLE"

        if total == 9 and dealer == 2 and count >= 1:
            return "DOUBLE"

        if total == 9 and dealer == 7 and count >= 3:
            return "DOUBLE"

    return action
