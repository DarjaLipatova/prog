# Blackjack bots.
#
# Gājieni: "pamatstratēģija" - zināmi labākie gājieni pret dīlera atvērto kārti.
# Likme:   Hi-Lo kāršu skaitīšana - ja kurpē palikušas daudz lielas kārtis,
#          spēlētājam ir priekšrocība, tāpēc liekam vairāk.
#
# Kārts ir teksts, piemēram "7H" (7 ercens), "KD" (kungs kāravs), "AS" (dūzis pīķis).
# Pēdējais simbols ir masts, viss pirms tā ir vērtība.

BOT_NAME = "Martins Fridenbergs"


# ---------------------------------------------------------------
# 1. Kārts vērtība: "7H" -> 7, "KD" -> 10, "AS" -> 11
# ---------------------------------------------------------------
def card_value(card):
    rank = card[:-1]                 # viss, izņemot pēdējo simbolu (mastu)
    if rank == "A":
        return 11
    if rank in ["T", "J", "Q", "K"]:
        return 10
    return int(rank)                 # "2".."9" -> skaitlis


# ---------------------------------------------------------------
# 2. Rokas punkti
# Atgriež divas lietas: punktus un vai rokā ir dūzis, kas skaitās kā 11
# (tādu roku sauc par "mīksto").
# ---------------------------------------------------------------
def hand_total(hand):
    total = 0
    aces = 0
    for card in hand:
        total = total + card_value(card)
        if card[:-1] == "A":
            aces = aces + 1
    # Ja punktu par daudz, dūzis skaitās 1, nevis 11 (atņemam 10).
    while total > 21 and aces > 0:
        total = total - 10
        aces = aces - 1
    soft = aces > 0                  # vēl palicis dūzis, kas skaitās 11
    return total, soft


# ---------------------------------------------------------------
# 3. Likme (Hi-Lo kāršu skaitīšana)
# Mazās kārtis (2-6) dod +1, lielās (10, J, Q, K, A) dod -1.
# Ja izspēlēts daudz mazo kāršu, kurpē palikušas lielās - tas ir labi mums.
# ---------------------------------------------------------------
def place_bet(bankroll, history, decks_remaining):
    count = 0
    for card in history:
        value = card_value(card)
        if value <= 6:
            count = count + 1
        elif value >= 10:
            count = count - 1

    # Skaitu dalām ar atlikušo kavu skaitu ("true count").
    # max(..., 0.5) - lai nekad nedalītu ar 0.
    true_count = count / max(decks_remaining, 0.5)

    if true_count > 1:
        bet = 10 + 40 * (true_count - 1)   # jo lielāks skaits, jo lielāka likme
    else:
        bet = 10                           # citādi minimālā likme

    # Likmei jābūt no 10 līdz 200 un ne vairāk, kā mums ir žetonu.
    bet = min(bet, 200, bankroll)
    bet = max(bet, 10)
    return int(bet)                        # turnīrs grib veselu skaitli


# ---------------------------------------------------------------
# 4. Gājiens: "HIT" (vilkt), "STAND" (stāvēt),
#             "DOUBLE" (dubultot likmi), "SPLIT" (dalīt pāri)
# ---------------------------------------------------------------
def decide_action(hand, dealer_upcard, history, can_double, can_split):
    dealer = card_value(dealer_upcard)     # dīlera kārts: 2..11 (11 = dūzis)
    total, soft = hand_total(hand)

    # --- Pāris: vai dalīt? ---
    if can_split:
        pair = card_value(hand[0])
        if pair == 11 or pair == 8:        # dūžus un astotniekus dala vienmēr
            return "SPLIT"
        if pair == 9 and dealer in [2, 3, 4, 5, 6, 8, 9]:
            return "SPLIT"
        if pair in [2, 3, 7] and dealer <= 7:
            return "SPLIT"
        if pair == 6 and dealer <= 6:
            return "SPLIT"
        if pair == 4 and dealer in [5, 6]:
            return "SPLIT"
        # desmitniekus un piecniekus nedala nekad - ejam tālāk

    # --- Mīkstā roka (dūzis skaitās 11) ---
    # Pēc vienas kārts paņemšanas nevar pārsist 21, tāpēc var riskēt vairāk.
    if soft:
        if total >= 19:
            return "STAND"
        if total == 18:
            if can_double and 3 <= dealer <= 6:
                return "DOUBLE"
            if dealer <= 8:
                return "STAND"
            return "HIT"
        if can_double and total == 17 and 3 <= dealer <= 6:
            return "DOUBLE"
        if can_double and total in [15, 16] and 4 <= dealer <= 6:
            return "DOUBLE"
        if can_double and total in [13, 14] and dealer in [5, 6]:
            return "DOUBLE"
        return "HIT"

    # --- Cietā roka (bez dūža, kas skaitās 11) ---
    if total >= 17:
        return "STAND"
    if total >= 13:
        # Dīlerim vāja kārts (2-6) - viņš bieži pārsitīs, tāpēc stāvam.
        if dealer <= 6:
            return "STAND"
        return "HIT"
    if total == 12:
        if 4 <= dealer <= 6:
            return "STAND"
        return "HIT"
    # Ar 9-11 punktiem nākamā kārts bieži dod labu summu - dubultojam.
    if can_double and total == 11 and dealer <= 10:
        return "DOUBLE"
    if can_double and total == 10 and dealer <= 9:
        return "DOUBLE"
    if can_double and total == 9 and 3 <= dealer <= 6:
        return "DOUBLE"
    return "HIT"


# ---------------------------------------------------------------
# 5. Pārbaude (palaižas tikai ar komandu: python bot.py)
# ---------------------------------------------------------------
if __name__ == "__main__":
    assert hand_total(["AS", "KD"]) == (21, True)
    assert hand_total(["TS", "6D", "AC"]) == (17, False)
    assert decide_action(["8S", "8D"], "TC", [], True, True) == "SPLIT"
    assert decide_action(["6S", "5D"], "6C", [], True, False) == "DOUBLE"
    assert decide_action(["6S", "5D"], "6C", [], False, False) == "HIT"
    assert decide_action(["TS", "6D"], "5C", [], True, False) == "STAND"
    assert place_bet(1000, [], 4.0) == 10
    assert place_bet(1000, ["2S"] * 20, 2.0) > 10    # daudz mazo kāršu izspēlētas -> lielāka likme
    assert place_bet(15, ["2S"] * 50, 1.0) == 15     # ne vairāk, kā ir žetonu
    print("OK")
