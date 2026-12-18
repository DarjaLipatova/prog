"""Izveido piecas vizualizācijas un HTML atskaiti no treniņa datiem."""
import html
import json
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from agent import HERE, OWN_MAP, SEED, TRAIN_START, SnakeEnv

REPORT = HERE / "report"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

def mean(values):
    return float(np.mean(values)) if values else 0.

def rolling(values, window=50):
    return [mean(values[max(0,i-window+1):i+1]) for i in range(len(values))]

def draw_board(ax, view):
    canvas = np.zeros((view.height,view.width))
    for r,c in view.walls: canvas[r,c] = 1
    for r,c in view.snake: canvas[r,c] = 2
    r,c = view.snake[0]; canvas[r,c] = 3
    if view.food:
        r,c = view.food; canvas[r,c] = 4
    ax.imshow(canvas, cmap=ListedColormap(["#f1f5f2","#495762","#50a776","#147344","#d95648"]), vmin=0,vmax=4)
    ax.set_xticks([]); ax.set_yticks([])

def write_report(args, policies, evaluated, avg, evaluation_maps, target_maps, best, curves, snapshots, valid_scores, experiments):
    REPORT.mkdir(exist_ok=True)
    names = list(policies); best_name=names[-1]
    label = lambda k:"Sava karte" if k==OWN_MAP else k
    captions={}

    fig,ax=plt.subplots(figsize=(11,6))
    for name,curve in curves.items():
        line, = ax.plot(np.arange(1,len(curve)+1),rolling(curve),label=name)
        ax.scatter(np.arange(1,len(curve)+1),curve,color=line.get_color(),s=3,alpha=.08)
    ax.set(xlabel="Treniņa spēle",ylabel="Āboli",title="Mācīšanās līkne (50 spēļu slīdošais vidējais)")
    ax.legend(); fig.tight_layout(); fig.savefig(REPORT/"1_macisanas.png",dpi=140); plt.close(fig)
    captions["1_macisanas.png"]=("1. Mācīšanās līkne",f"Labākā validācijas konfigurācija: {best}. Tās pirmo 50 spēļu vidējais ir {mean(curves[best][:50]):.2f}, pēdējo 50 – {mean(curves[best][-50:]):.2f} āboli.")

    fig,axes=plt.subplots(1,3,figsize=(10,4))
    for ax,(ep,score,view) in zip(axes,snapshots[best]):
        draw_board(ax,view); ax.set_title(f"Pēc {ep} spēlēm\n{score} āboli")
    fig.suptitle("Viena kontrolspēle, vienāds seed; garākās čūskas kadrs")
    fig.tight_layout(); fig.savefig(REPORT/"2_pirms_pec.png",dpi=140); plt.close(fig)
    snap = snapshots[best]
    captions["2_pirms_pec.png"]=("2. Pirms un pēc",f"Kontrolspēlē pēc 10, 100 un 1000 treniņiem iegūti attiecīgi {snap[0][1]}, {snap[1][1]} un {snap[2][1]} āboli. Viena spēle neparāda visu aģenta stabilitāti.")

    fig,ax=plt.subplots(figsize=(10,5))
    x=np.arange(len(evaluation_maps))
    for i,name in enumerate(names):
        ax.bar(x+(i-1)*.25,[avg[name][m] for m in evaluation_maps],.25,label=name)
    ax.set_xticks(x,[label(m) for m in evaluation_maps]); ax.set_ylabel("Vidēji āboli (20 spēles)"); ax.legend()
    fig.tight_layout(); fig.savefig(REPORT/"3_salidz.png",dpi=140); plt.close(fig)
    overall=lambda n:mean([avg[n][m] for m in target_maps])
    captions["3_salidz.png"]=("3. Aģentu salīdzinājums",f"Trijās turnīra kartēs nejaušais: {overall(names[0]):.2f}, bāzes: {overall(names[1]):.2f}, labākais: {overall(best_name):.2f} āboli. Savā netrenētajā kartē: {avg[best_name][OWN_MAP]:.2f} āboli.")

    fig,ax=plt.subplots(figsize=(10,5)); bottom=np.zeros(len(evaluation_maps))
    reasons=("siena","ķermenis","riņķošana","limits","uzvara")
    for reason,color in zip(reasons, ["#dc6c5a","#d9a14d","#557da5","#97a5aa","#439464"]):
        counts=[sum(r[1]==reason for r in evaluated[best_name][m]) for m in evaluation_maps]
        ax.bar(x,counts,bottom=bottom,label=reason,color=color); bottom+=counts
    ax.set_xticks(x,[label(m) for m in evaluation_maps]); ax.set_ylabel("Spēļu skaits"); ax.legend(ncol=3)
    fig.tight_layout(); fig.savefig(REPORT/"4_naves.png",dpi=140); plt.close(fig)
    death_counts=Counter(r[1] for rows in evaluated[best_name].values() for r in rows if r[1]!="uzvara")
    top=death_counts.most_common(1)
    captions["4_naves.png"]=("4. Nāves iemesli",f"Biežākais spēles beigu iemesls: {top[0][0]} ({top[0][1]} spēles)." if top else "Visas spēles beidzās ar uzvaru.")

    fig,axes=plt.subplots(2,3,figsize=(12,8)); max_deaths=0
    grids=[]
    for m in evaluation_maps:
        env=SnakeEnv(m,seed=SEED); grid=np.zeros((env.height+2,env.width+2))
        for _,reason,pos,_ in evaluated[best_name][m]:
            if pos is not None:
                r,c=pos; grid[r+1,c+1]+=1
        max_deaths=max(max_deaths,grid.max()); grids.append((env,grid))
    for ax,(m,(env,grid)) in zip(axes.flat,zip(evaluation_maps,grids)):
        base=np.ones_like(grid)
        for r,c in env.walls: base[r+1,c+1]=0
        base[0,:]=base[-1,:]=base[:,0]=base[:,-1]=0
        ax.imshow(base,cmap=ListedColormap(["#64717c","#edf2ef"]),vmin=0,vmax=1)
        img=ax.imshow(np.ma.masked_where(grid==0,grid),cmap="Reds",vmin=0,vmax=max(max_deaths,1),alpha=.85)
        ax.set_title(label(m)); ax.set_xticks([]); ax.set_yticks([])
    for ax in list(axes.flat)[len(grids):]: ax.axis("off")
    fig.colorbar(img,ax=axes.ravel().tolist(),label="Nāves gadījumi",shrink=.75)
    fig.savefig(REPORT/"5_siltumkarte.png",dpi=140,bbox_inches="tight"); plt.close(fig)
    captions["5_siltumkarte.png"]=("5. Nāves vietu siltumkarte","Sarkanā krāsa rāda, kur beidzās spēles. Ārējā josla ļauj attēlot arī triecienus ārpus kartes.")

    notice=("IZMĒĢINĀJUMA ATSKAITE: kopīgo karšu vietā izmantotas lokāli izveidotas aizstājējkartes. Palaid train.py ar pasniedzēja oriģinālajām kartēm." if args.demo_label else "Vērtēšana veikta uz projekta kopīgajām kartēm.")
    headers=["Aģents"]+[label(m) for m in evaluation_maps]
    rows=[[n]+[f"{avg[n][m]:.2f}" for m in evaluation_maps] for n in names]
    table="|"+"|".join(headers)+"|\n|"+"|".join(["---"]*len(headers))+"|\n"+"\n".join("|"+"|".join(row)+"|" for row in rows)
    experiments_table="| Eksperiments | Parametri (α, γ; ε kritums) | Treniņa kartes | Validācijas vidējais |\n|---|---|---|---:|\n"+"\n".join(f"| {n} | {cfg['alpha']}, {cfg['gamma']}; {cfg['decay']}; papildu atl. {cfg.get('shaping',0)} | {', '.join(ms)} | {valid_scores[n]:.2f} |" for n,cfg,ms in experiments)
    wall_note = (f"Bāzes aģents: karte_1 {avg['Bāze']['karte_1']:.2f}, "
                 f"karte_2 {avg['Bāze']['karte_2']:.2f}, karte_3 {avg['Bāze']['karte_3']:.2f} āboli. "
                 f"Labākais: karte_2 {avg[best_name]['karte_2']:.2f}, karte_3 {avg[best_name]['karte_3']:.2f}. "
                 "Sienas var paslēpt vajadzīgo informāciju par ceļu aiz šķēršļa; lokālā pazīme neapraksta visu karti.")
    text=f"""# Čūska, kas mācās — Sabīne Turlaja

{notice}

## Palaišana
No repozitorija saknes: `python snake/sabine_turlaja/train.py` un `python snake/sabine_turlaja/live.py`.
Nepieciešams Python ar tkinter, numpy un matplotlib. Kopīgo snake_env.py un maps/ nemaina.
Windows PowerShell, ja jau ir .venv: `uv pip install --python .venv\\Scripts\\python.exe numpy matplotlib`,
tad `.\\.venv\\Scripts\\python.exe .\\snake\\sabine_turlaja\\train.py`.
Animācija: palaid live.py bez slēdžiem, lai atvērtu logu. Train.py saglabā iemācīto tabulu un pārraksta atskaiti.
Pirms Pull Request pārliecinies, ka atskaite vairs nav atzīmēta kā izmēģinājuma atskaite.

## Eksperimenti
{args.episodes} spēles katrai konfigurācijai; RNG seed 42, treniņa spēles seed 1001–{TRAIN_START+args.episodes}; modeļa izvēle – 10000–10011; testa spēles – 42–61.
{experiments_table}

## Testa rezultāti (vidēji āboli, 20 spēles)
{table}

Labākais pēc validācijas: **{best}**. Sava karte netika izmantota ne treniņā, ne modeļa izvēlē.
{chr(10).join('- '+title+': '+c for title,c in captions.values())}

## Secinājums
{wall_note}
Q vērtības mācās no atalgojuma. Bāzes pazīmes redz tikai blakus esošus šķēršļus; relatīvās pazīmes ļauj atšķirt tuvākos šķēršļus, bet neplāno ceļu. Brīvo izeju pazīmes saskaita tuvākās pieejamās šūnas. Lielāks karšu dažādums treniņā var palīdzēt pārnesei. Rezultāti ir mērījumi ar šīm kartēm, nevis garantija citās.

## Aizstāvēšana
- Q(s,a) ir gaidāmā atalgojuma novērtējums; α nosaka atjauninājuma lielumu, γ – nākotnes atalgojuma nozīmi.
- ε=0 nozīmē neizpētīt jaunas darbības, ε=1 – vienmēr izpētīt nejauši.
- Pilna laukuma kodējums radītu pārāk daudz atšķirīgu stāvokļu.
- BFS izmanto zināmu karti ceļa atrašanai, bet mans aģents izmanto tikai iemācītās Q vērtības.

[Grafiskā atskaite](report/report.html)
"""
    (HERE/"README.md").write_text(text,encoding="utf-8")
    (REPORT/"rezultati.txt").write_text(table,encoding="utf-8")
    head="".join("<th>"+html.escape(t)+"</th>" for t in headers)
    body="".join("<tr>"+"".join("<td>"+html.escape(t)+"</td>" for t in row)+"</tr>" for row in rows)
    fig_html="".join(f'<section><h2>{title}</h2><img src="{file}" alt="{title}"><p>{html.escape(c)}</p></section>' for file,(title,c) in captions.items())
    ex_html="".join(f"<tr><td>{html.escape(n)}</td><td>{', '.join(ms)}</td><td>{valid_scores[n]:.2f}</td></tr>" for n,_,ms in experiments)
    page=f"""<!doctype html><html lang="lv"><meta charset="utf-8"><title>Q-learning — Sabīne</title>
<style>body{{margin:40px auto;max-width:1000px;padding:0 24px;font:16px/1.6 Arial;color:#243b35}}h1{{font-size:36px}}section{{border-top:1px solid #d5e0dc;padding:18px 0}}img{{width:100%;height:auto}}td,th{{border:1px solid #d5e0dc;padding:8px;text-align:right}}td:first-child,th:first-child{{text-align:left}}table{{border-collapse:collapse;width:100%;font-size:14px}}th{{background:#e5eee9}}.notice{{background:#f9edd8;padding:12px}}</style>
<h1>Čūska, kas mācās</h1><p>Sabīne Turlaja · Q-learning</p><p class="notice">{html.escape(notice)}</p>
<p>Katram eksperimentam {args.episodes} treniņa spēles; validācija 10000–10011, neatkarīgs tests 42–61. Skat. 1.–5. attēlu.</p>
<h2>Eksperimentu validācija</h2><table><tr><th>Eksperiments</th><th>Treniņa kartes</th><th>Vidēji āboli</th></tr>{ex_html}</table>
<h2>Testa rezultāti</h2><table><tr>{head}</tr>{body}</table><p>{html.escape(wall_note)}</p>{fig_html}</html>"""
    (REPORT/"report.html").write_text(page,encoding="utf-8")
    summary = {"winner": best, "episodes_per_experiment": args.episodes,
               "demo": args.demo_label, "validation": valid_scores,
               "evaluation": {name:{label(m): {"mean":avg[name][m],
                   "scores":[r[0] for r in evaluated[name][m]],
                   "deaths":dict(Counter(r[1] for r in evaluated[name][m]))}
                   for m in evaluation_maps} for name in names}}
    (REPORT / "results.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Gatavs:",best,avg[best_name],flush=True)
