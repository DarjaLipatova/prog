# Blackjack bota (Petera_bots) izstrāde — darba piezīmes

Pēdējoreiz atjaunots: 2026-11-27. Darbs **apturēts**, likmju regulēšana nav pabeigta.

## Stāvoklis
- Bots: `../bot.py` (BOT_NAME `Petera_bots`), jau iekļauts git (commit `770f0de`).
- **Spēles loģika ir galīga un pārbaudīta**: EV aprēķins pēc atlikušajām kārtīm. Tas ņem vērā turnīra noteikumus:
  dīleris stāv uz visiem 17, dīleris nepaskatās slēpto kārti (dīlera blackjack paņem arī dubultotās/sadalītās likmes),
  pēc SPLIT drīkst dubultot (DAS), dūžus sadalot — viena kārts, atkārtotas sadalīšanas nav.
  Pāru tabula sakrīt ar DAS pamatstratēģiju. Paula bots to nedara: tas pieņem, ka DAS nav.
- `place_bet` ~5 ms, `decide_action` <1 ms (limits 0,5 s).
- **Likmju parametri ir PAGAIDU**: `BASE_BET=50, LOW_EDGE=-0.012, EDGE_GAIN=12, TARGET=1.35, ENDGAME_ROUNDS=20`.
- Bots skaita partijas savā `_state` (pieņem 100 partijas) un pēc `decks_remaining` nosaka kavu skaitu.

## Jāsakārto bot.py
- Drukas kļūdas docstring/komentāros ("priekslrocibu"), atsauce uz neesošu "README", viens ne-ASCII `š` docstring.

## Rīki (šajā mapē)
- `table_sim.py` — vairāku botu galds ar kopīgu kurpi, tie paši noteikumi kā `tournament.py`.
  Lauks: Pauls, Petera_bots, YOLO (test_bot), Flat25 un HiLo (tipiski studentu boti).
  - `python table_sim.py record 2200 0 record.pkl` — mans bots spēlē ar vienības likmēm un katrai partijai saglabā
    (edge, iznākums vienībās, papildlikmes). ~5 min, 11 procesi.
  - `python table_sim.py full N 50000 full.pkl` — visi boti ar īstajām likmēm (validācijai uz citām sēklām).
- `tune.py record.pkl` — vektorizēti (numpy) novērtē tūkstošiem likmju politiku bezsaistē,
  mēra uzvaras varbūtību turnīrā (mans gala bankrolls > visu pārējo).
  `record.pkl` bija pagaidu mapē un var būt pazudis, tad jāģenerē no jauna.
- `sim.py`, `variants.py`, `bench.py`, `strategy.py` — Paula bota analīzes skripti (pēdējos divos ceļš uz botu ir iekodēts).
- **Nedarbini kopā ar tic-tac-toe testiem**: tie ir laika jutīgi.

## Atklājumi (Paula bota analīze)
- Paula bots spēlē gandrīz perfekti (pareizi modelē "no-peek"), bet pieņem, ka nav DAS.
- Likmes: Pauls ~80% partiju liek 10, tāpēc 400 simulētos turnīros beidza virs 1500 **0%** gadījumu. Fiksēti 50 dod 15,5%.
  Turnīrā uzvar maksimums, tāpēc vajag lielāku dispersiju, nevis tikai labāko vidējo.
- Svaigas kurpes priekšrocība šiem noteikumiem ir ap −0,8%.
- YOLO-17 (test_bot) vienmēr liek 200, tāpēc reizēm beidz ar ļoti daudz. Tas ir bīstams pretinieks "maksimuma" turnīrā.

## Nākamie soļi
1. Ja vajag, ģenerēt `record.pkl` → palaist `tune.py` → izvēlēties parametrus ar augstāko uzvaras %.
2. Validēt ar `full` režīmu uz citām sēklām.
3. Ielikt parametrus `../bot.py`, sakārtot komentārus, palaist `python ../bot.py` pašpārbaudi.
