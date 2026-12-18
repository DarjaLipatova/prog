# Blackjack bots — Martins Fridenbergs

Fails: `bot.py` (tikai standarta bibliotēka). Pārbaude: `python bot.py`.

## Gājieni — pamatstratēģija (`decide_action`)

Trīs daļas, katra ir vienkārši `if` nosacījumi pret dīlera atvērto kārti:

1. **Pāris:** dūžus un astotniekus dala vienmēr, desmitniekus un piecniekus nekad, pārējos atkarībā no dīlera kārts.
2. **Mīkstā roka** (dūzis skaitās 11): pēc `HIT` nevar pārsist 21, tāpēc var riskēt — biežāk velk un dubulto.
3. **Cietā roka:** ar 13–16 pret dīlera 2–6 apstājas (dīlerim liela iespēja pārsist), ar 9–11 dubulto.

## Likme — Hi-Lo kāršu skaitīšana (`place_bet`)

Katra redzētā kārts: 2–6 → +1, 7–9 → 0, 10/A → −1. Summu dala ar atlikušo kavu skaitu (*true count*).
Ja *true count* > 1, kurpē palikušas daudz lielas kārtis un spēlētājam ir priekšrocība:
likme = `10 + 40 × (true count − 1)`. Citādi 10. Likme vienmēr `int` robežās 10..min(200, bankroll).

## Rezultāts

`tournament_cli.py --turniri 20 --seed 1 --kavas 8` (18 boti): vidēji **1139,5 žetoni** (lielākais vidējais),
vidējā vieta 7,5, 0 izstāšanās, 0 kļūdu, lēnākais izsaukums 0,4 ms.
(Ar noklusējuma 4 kavām un 18 botiem turnīra programmā partijas vidū beidzas kārtis, tāpēc 8 kavas.)

Vienkāršotā versija (bez pāru tabulas un mīksto roku dubultošanas) bija pēdējā ar 860 žetoniem — tāpēc
pilnā tabula ir vērtīga.
