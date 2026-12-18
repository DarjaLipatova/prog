"""Izveido pašpietiekamu SVG/HTML atskaiti no train.py rezultātiem."""
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
REPORT = HERE / "report"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from snake_env import load_map, map_names  # noqa: E402

COLORS = {"random": "#8a96a3", "baseline": "#f2b84b", "best": "#34b77a"}
AGENT_LABELS = {"random": "Nejaušais", "baseline": "Q tabula (bāze)", "best": "Labākais Q"}
REASONS = (("siena", "Siena"), ("ķermenis", "Ķermenis"),
           ("riņķošana", "Riņķošana"), ("uzvara", "Uzvara"))


def moving_average(values, window=100):
    result, total = [], 0.0
    for i, value in enumerate(values):
        total += value
        if i >= window:
            total -= values[i - window]
        result.append(total / min(i + 1, window))
    return result


def _text(x, y, value, size=13, fill="#344252", anchor="middle", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'font-family="Arial,sans-serif" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}">{html.escape(str(value))}</text>')


def _start(width, height, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="#fbfcfd"/>'
            + _text(width / 2, 28, title, 18, "#202b38", weight="bold"))


def _board(svg, x, y, map_name, snake, food, size=13, title=None):
    map_path = str((HERE / "karte").resolve()) if map_name == "Enia" else map_name
    height, width, walls, _ = load_map(map_path)
    if title:
        svg.append(_text(x + width * size / 2, y - 10, title, 13, "#263341", weight="bold"))
    snake_cells = {tuple(cell): i for i, cell in enumerate(snake or [])}
    food_cell = tuple(food) if food else None
    for r in range(height):
        for c in range(width):
            px, py = x + c * size, y + r * size
            cell = (r, c)
            color = "#536273" if cell in walls else "#edf1f4"
            if cell in snake_cells:
                color = "#168a59" if snake_cells[cell] == 0 else "#4cbb83"
            if cell == food_cell:
                color = "#e85057"
            svg.append(f'<rect x="{px}" y="{py}" width="{size}" height="{size}" '
                       f'fill="{color}" stroke="#d5dce2" stroke-width="0.7"/>')


def learning_svg(curves):
    width, height = 1100, 500
    left, right, top, bottom = 75, 1060, 55, 410
    values = [v for series in curves.values() for v in moving_average(series)]
    maximum = max(1, max(values, default=1))
    svg = [_start(width, height, "Āboli spēlē: slīdošais vidējais (100 epizodes)")]
    for tick in range(5):
        y = bottom - tick / 4 * (bottom - top)
        svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#e1e6eb"/>')
        svg.append(_text(left - 12, y + 4, f"{maximum * tick / 4:.1f}", 11, anchor="end"))
    svg += [f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#536273"/>',
            f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#536273"/>',
            _text(width / 2, 460, "Treniņa epizode", 13)]
    palette = ("#68778a", "#e4a834", "#458ac7", "#31a575")
    legend_y = 48
    for index, (name, raw) in enumerate(curves.items()):
        smooth = moving_average(raw)
        stride = max(1, len(smooth) // 600)
        sampled = list(range(0, len(smooth), stride))
        if sampled[-1] != len(smooth) - 1:
            sampled.append(len(smooth) - 1)
        points = []
        for i in sampled:
            px = left + i / max(1, len(smooth) - 1) * (right - left)
            py = bottom - smooth[i] / maximum * (bottom - top)
            points.append(f"{px:.1f},{py:.1f}")
        color = palette[index % len(palette)]
        svg.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>')
        lx = left + (index % 2) * 490
        ly = legend_y + (index // 2) * 20
        svg.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 25}" y2="{ly}" stroke="{color}" stroke-width="3"/>')
        svg.append(_text(lx + 33, ly + 4, name, 11, anchor="start"))
    svg.append("</svg>")
    (REPORT / "learning_curves.svg").write_text("".join(svg), encoding="utf-8")


def checkpoints_svg(checkpoints):
    width, height = 1100, 410
    svg = [_start(width, height, "Izvēlētā politika pēc 10, 100 un 1000 treniņa spēlēm")]
    for column, count in enumerate((10, 100, 1000)):
        entry = checkpoints[str(count)]
        x = 70 + column * 350
        _board(svg, x, 72, "karte_1", entry["snake"], entry["food"], 16,
               f"Pēc {count} spēlēm")
        svg.append(_text(x + 128, 350, f"Kontroles spēle: {entry['score']} āboli; {entry['reason']}", 12))
    svg.append("</svg>")
    (REPORT / "checkpoints.svg").write_text("".join(svg), encoding="utf-8")


def comparison_svg(evaluation):
    maps = list(evaluation["best"].keys())
    width, height = 1100, 520
    left, right, top, bottom = 75, 1060, 80, 420
    maximum = max(1, max(data["mean"] for agent in ("random", "baseline", "best")
                         for data in evaluation[agent].values()))
    svg = [_start(width, height, "Ābolu vidējais skaits vienā spēlē pa kartēm")]
    for tick in range(5):
        y = bottom - tick / 4 * (bottom - top)
        svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#e1e6eb"/>')
        svg.append(_text(left - 10, y + 4, f"{maximum*tick/4:.1f}", 11, anchor="end"))
    group = (right - left) / len(maps)
    bar_w = min(31, group / 4)
    for map_index, map_name in enumerate(maps):
        cx = left + (map_index + 0.5) * group
        svg.append(_text(cx, bottom + 22, map_name, 11))
        for agent_index, agent in enumerate(("random", "baseline", "best")):
            value = evaluation[agent][map_name]["mean"]
            bar_h = value / maximum * (bottom - top)
            x = cx + (agent_index - 1) * (bar_w + 4) - bar_w / 2
            y = bottom - bar_h
            svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{bar_h:.1f}" fill="{COLORS[agent]}"/>')
            svg.append(_text(x + bar_w / 2, y - 4, f"{value:.1f}", 9))
    for index, agent in enumerate(("random", "baseline", "best")):
        x = left + index * 205
        svg.append(f'<rect x="{x}" y="470" width="14" height="14" fill="{COLORS[agent]}"/>')
        svg.append(_text(x + 22, 482, AGENT_LABELS[agent], 11, anchor="start"))
    svg.append("</svg>")
    (REPORT / "comparison.svg").write_text("".join(svg), encoding="utf-8")


def deaths_svg(evaluation):
    maps = list(evaluation["best"].keys())
    width, height = 1100, 480
    left, right, top, bottom = 80, 1060, 70, 390
    svg = [_start(width, height, "Labākā aģenta spēļu beigu iemesli katrā kartē")]
    colors = {"siena": "#df625c", "ķermenis": "#e5a63b", "riņķošana": "#8271c7", "uzvara": "#39a879"}
    group = (right - left) / len(maps)
    for i, map_name in enumerate(maps):
        values = evaluation["best"][map_name]["deaths"]
        total = max(1, sum(values.values()))
        x0 = left + i * group + group * 0.25
        bar_w, y = group * 0.5, bottom
        for reason, label in REASONS:
            h = values[reason] / total * (bottom - top)
            y -= h
            svg.append(f'<rect x="{x0:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{colors[reason]}"/>')
            if h > 16:
                svg.append(_text(x0 + bar_w / 2, y + h / 2 + 4, values[reason], 11, "white", weight="bold"))
        svg.append(_text(x0 + bar_w / 2, bottom + 22, map_name, 11))
    for i, (reason, label) in enumerate(REASONS):
        x = left + i * 230
        svg.append(f'<rect x="{x}" y="438" width="14" height="14" fill="{colors[reason]}"/>')
        svg.append(_text(x + 22, 450, label, 11, anchor="start"))
    svg.append("</svg>")
    (REPORT / "death_reasons.svg").write_text("".join(svg), encoding="utf-8")


def heatmaps_svg(evaluation):
    maps = list(evaluation["best"].keys())
    width, height, tile = 1120, 640, 12
    svg = [_start(width, height, "Labākā aģenta nāves vietas")]
    all_values = [v for counts in evaluation["death_heat"].values() for v in counts.values()]
    peak = max(1, max(all_values, default=1))
    for i, map_name in enumerate(maps):
        col, row = i % 3, i // 3
        x, y = 55 + col * 355, 80 + row * 285
        svg.append(_text(x + 96, y - 12, map_name, 13, weight="bold"))
        map_path = str((HERE / "karte").resolve()) if map_name == "Enia" else map_name
        h, w, walls, _ = load_map(map_path)
        counts = evaluation["death_heat"].get(map_name, {})
        for r in range(h):
            for c in range(w):
                count = counts.get(f"{r},{c}", 0)
                if (r, c) in walls:
                    color = "#536273"
                else:
                    intensity = count / peak
                    red = 245
                    green = int(246 - 175 * intensity)
                    blue = int(250 - 195 * intensity)
                    color = f"#{red:02x}{green:02x}{blue:02x}"
                svg.append(f'<rect x="{x+c*tile}" y="{y+r*tile}" width="{tile}" height="{tile}" '
                           f'fill="{color}" stroke="#cfd7de" stroke-width="0.35"/>')
                if count and (r, c) in walls:
                    svg.append(f'<circle cx="{x+(c+0.5)*tile}" cy="{y+(r+0.5)*tile}" '
                               f'r="4.2" fill="#e85057" stroke="white" stroke-width="0.8"/>')
    svg.append(_text(width / 2, 625, "Bālāka intensitāte = vairāk nāves gadījumu šūnā", 12))
    svg.append("</svg>")
    (REPORT / "heatmaps.svg").write_text("".join(svg), encoding="utf-8")


def write_readme(payload):
    rows = payload["experiments"]
    evaluation = payload["evaluation"]
    winner = payload["winner"]
    overall = evaluation["best"]
    overall_mean = sum(item["mean"] for item in overall.values()) / len(overall)
    lines = ["# Enia — Q-learning čūska", "",
             "Uzdevuma prasības: [snake/RULES.md](../RULES.md).", "",
             "## Eksperimenti", "",
             "| Variants | Kartes | Epizodes | Validācijas vidējie āboli | Q stāvokļi |",
             "|---|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['name']} | {', '.join(row['maps'])} | {row['episodes']} | "
                     f"{row['validation_mean']:.2f} | {row['states']} |")
    lines += ["", f"Labākais variants pēc validācijas: **{winner}**.",
              f"Izvēlētā aģenta vidējais rezultāts sešās pārbaudes kartēs: **{overall_mean:.2f} āboli spēlē**.", "",
              "## Secinājumi", "",
              f"Uz sienu kartēm labākais aģents vidēji ieguva {evaluation['best']['karte_2']['mean']:.2f} "
              f"ābolus kartē 2 un {evaluation['best']['karte_3']['mean']:.2f} kartē 3, kamēr nejaušais ieguva "
              f"{evaluation['random']['karte_2']['mean']:.2f} un {evaluation['random']['karte_3']['mean']:.2f}. "
              "Sienas samazina rezultātu, jo bāzes Q tabula redz tikai tūlītējās briesmas, kustības virzienu un ābola pusi; tā neattēlo visu karti vai maršrutu.", "",
              f"Uz netrenētās Enia kartes aģents ieguva {evaluation['best']['Enia']['mean']:.2f} ābolus spēlē, "
              f"salīdzinot ar nejaušā aģenta {evaluation['random']['Enia']['mean']:.2f}; tas rāda pārnesi uz savu karti.", "",
              "## Novērtējums", "",
              "Salīdzinājums lieto nejaušo politiku, bāzes Q tabulu un labāko tabulu uz vienādām sēklām. "
              "`karte.txt` apmācībā netika izmantota, tāpēc tās rezultāts rāda pārnesi uz neredzētu karti.", "",
              "## Atskaites grafiki", "",
              "[Atvērt automātiski izveidoto HTML atskaiti](report/report.html).", "",
              "## Palaišana", "", "```powershell", "python snake/Enia/live.py",
              "python snake/Enia/train.py", "python snake/Enia/report.py",
              "python snake/tournament.py", "```", ""]
    (HERE / "README.md").write_text("\n".join(lines), encoding="utf-8")


def generate_report(payload):
    # Pārrēķina nāves šūnas ar sadursmes mērķi, nevis pēdējo derīgo galvas pozīciju.
    from train import greedy_game

    saved_q = json.loads((HERE / "q_table.json").read_text(encoding="utf-8"))
    q_table = saved_q["q"]
    features = payload.get("winner_features", saved_q.get("features", "basic"))
    map_lookup = {name: name for name in payload["evaluation"]["best"] if name != "Enia"}
    map_lookup["Enia"] = str((HERE / "karte").resolve())
    heatmaps = {}
    for label, map_name in map_lookup.items():
        counts = {}
        for seed in range(42, 62):
            game = greedy_game(q_table, features, map_name, seed)
            cell = game["death_cell"]
            if cell is not None:
                height, width, _, _ = load_map(map_name)
                cell = (min(max(cell[0], 0), height - 1),
                        min(max(cell[1], 0), width - 1))
                coord = f"{cell[0]},{cell[1]}"
                counts[coord] = counts.get(coord, 0) + 1
        heatmaps[label] = counts
    payload["evaluation"]["death_heat"] = heatmaps
    (HERE / "training_results.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )

    REPORT.mkdir(parents=True, exist_ok=True)
    learning_svg(payload["curves"])
    checkpoints_svg(payload["checkpoints"])
    comparison_svg(payload["evaluation"])
    deaths_svg(payload["evaluation"])
    heatmaps_svg(payload["evaluation"])
    sections = [
        ("Mācīšanās līkne", "learning_curves.svg",
         "1. attēlā redzams ābolu skaita slīdošais vidējais katrā eksperimentā. Attāluma pazīmes, vairāku karšu apmācība un atalgojuma maiņa tika salīdzināta ar bāzi; labāko variantu izvēlējās pēc validācijas."),
        ("Pēc 10, 100 un 1000 spēlēm", "checkpoints.svg",
         "2. attēls salīdzina izvēlētās politikas stāvokli pēc noteikta treniņa spēļu skaita, izspēlējot atsevišķu kontroles spēli."),
        ("Nejaušais, bāzes un labākais aģents", "comparison.svg",
         "3. attēlā visi trīs aģenti spēlē vienas un tās pašas sēklas katrā kartē; savas kartes rezultāts novērtē pārnesi."),
        ("Spēļu beigu iemesli", "death_reasons.svg",
         "4. attēlā redzams labākā aģenta sadursmju ar sienu un ķermeni, riņķošanas un uzvaru sadalījums pa kartēm."),
        ("Nāves vietu siltumkartes", "heatmaps.svg",
         "5. attēlā krāsu intensitāte rāda šūnas, kurās izvēlētais aģents visbiežāk beidza spēli; sadursmes ar sienu atzīmētas ar sarkanu punktu."),
    ]
    toc = "".join(f'<li><a href="#fig{i}">{html.escape(title)}</a></li>'
                  for i, (title, _, _) in enumerate(sections, 1))
    body = "".join(f'<section id="fig{i}"><h2>{i}. att. {html.escape(title)}</h2>'
                    f'<img src="{filename}" alt="{html.escape(title)}"><p>{html.escape(note)}</p></section>'
                    for i, (title, filename, note) in enumerate(sections, 1))
    evaluation = payload["evaluation"]
    maps = list(evaluation["best"].keys())
    result_table = "".join(
        f"<tr><th>{html.escape(map_name)}</th>"
        + "".join(f"<td>{evaluation[agent][map_name]['mean']:.2f}</td>"
                 for agent in ("random", "baseline", "best")) + "</tr>"
        for map_name in maps)
    wall_note = (f"Uz kartēm ar sienām labākais Q aģents ieguva "
                 f"{evaluation['best']['karte_2']['mean']:.2f} ābolus kartē 2 un "
                 f"{evaluation['best']['karte_3']['mean']:.2f} kartē 3. "
                 f"Uz netrenētās Enia kartes tas ieguva {evaluation['best']['Enia']['mean']:.2f}, "
                 f"pret nejaušā aģenta {evaluation['random']['Enia']['mean']:.2f}.")
    page = f'''<!doctype html><html lang="lv"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Enia — Q-learning čūska</title>
<style>body{{font:16px/1.55 Arial,sans-serif;max-width:1120px;margin:2rem auto;padding:0 1rem;color:#20242a}}
img{{display:block;max-width:100%;height:auto;border:1px solid #ccd2d8}}section{{margin:2.5rem 0}}
table{{border-collapse:collapse}}td,th{{border:1px solid #b9c1c8;padding:.45rem .7rem;text-align:right}}th:first-child{{text-align:left}}</style>
</head><body><h1>Čūska, kas mācās ar Q-learning</h1>
<p>Q tabulas aģents trenēts ar seed=42 reproducējamu procesu; turnīra sēklas 42–61 treniņā netika lietotas. "Enia" karte bija atstāta pārneses novērtējumam.</p>
<h2>Satura rādītājs</h2><ol>{toc}</ol>{body}
<h2>Ābolu vidējais skaits spēlē</h2><table><thead><tr><th>Karte</th><th>Nejaušais</th><th>Bāzes Q</th><th>Labākais Q</th></tr></thead><tbody>{result_table}</tbody></table>
<p>{html.escape(wall_note)}</p>
<p>Q-learning politika tiek izvēlēta pēc validācijas kartēm 1–3; turnīra sēklas 42–61 tiek izmantotas tikai gala salīdzinājumam.</p>
</body></html>'''
    (REPORT / "report.html").write_text(page, encoding="utf-8")
    write_readme(payload)


def main():
    payload = json.loads((HERE / "training_results.json").read_text(encoding="utf-8"))
    generate_report(payload)
    print("Atskaite izveidota:", REPORT / "report.html")


if __name__ == "__main__":
    main()
