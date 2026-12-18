# Circuit Q

Čūskas aģents, kas apgūst gājienus ar Q tabulu kursa kopīgajā vidē. Modeļa izvēlei lietotas sēklas 420–431. Gala salīdzinājumam lietotas turnīra sēklas 42–61, kuras treniņā un modeļa izvēlē neizmantoju.

| Eksperiments | Treniņa spēles | Validācijā vidēji āboli 1.–3. kartē |
|---|---:|---:|
| Bāzes Q tabula (11 pazīmes) | 6 000 | 11,92 |
| Relatīvas pazīmes | 6 000 | 11,14 |
| Treniņš vairākās kartēs | 6 000 | 7,78 |
| Divu soļu skats | 6 000 | 7,92 |
| Tuvuma signāls treniņā | 6 000 | 15,67 |
| Brīvās izejas | 24 000 | **23,78** |
| Brīvās izejas ar tuvuma atalgojumu | 24 000 | 22,61 |

| Gala pārbaude | Nejaušs | Bāze | Labākais |
|---|---:|---:|---:|
| 1. karte | 0,00 | 20,35 | 31,95 |
| 2. karte | 0,00 | 9,15 | 26,05 |
| 3. karte | 0,05 | 2,30 | 16,15 |
| 4. karte | 0,15 | 0,85 | 8,55 |
| 5. karte | 0,00 | 0,65 | 1,15 |
| Sava karte, izmantota tikai vērtēšanai | 0,00 | 2,70 | 12,55 |

Katrā treniņa solī aģents novērtē ābola virzienu, sadursmes risku un brīvās izejas tūlīt pēc iespējamā gājiena. Q tabula iemācās, kurš gājiens šādos apstākļos dod labāku rezultātu. Paplašinātajās versijās samazināju mācīšanās soli α un nejaušo gājienu īpatsvaru ε, lai ilgākā treniņā iemācītās vērtības mainītos pakāpeniskāk. Papildu tuvuma atalgojums šajā salīdzinājumā pazemināja validācijas rezultātu. Sava karte pārbaudē sasniedza 12,55 ābolus spēlē, bet serpentīnā aģentam joprojām grūti atrast ābolu aiz gaiteņa pagrieziena.

[Grafiskā atskaite](report/report.html) parāda mācīšanās līkni, 10/100/1000 spēļu salīdzinājumu, rezultātus visās kartēs un nāves iemeslus un vietas.

```sh
python -m pip install -r snake/matiss_pilans/requirements.txt
python snake/matiss_pilans/live.py
python snake/matiss_pilans/train.py
```

Demonstrācija ar Tkinter rāda 1 000 treniņa spēles izvēlētajā kartē. Samazini ātrumu līdz 1–4, lai redzētu katru gājienu. Laukumā ar atstarpes taustiņu vari ieturēt pauzi. Pilnās apmācības rezultāti ir atskaitē. Turnīram pietiek ar Python standarta bibliotēku un jau saglabāto `q_table.json`.
