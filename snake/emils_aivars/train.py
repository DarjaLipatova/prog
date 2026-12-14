"""Pilnais Q-learning treniņš un automātiska atskaite."""
import argparse
import json
import random
from collections import Counter
from html import escape
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from agent import HERE
from common import MAPS, ALL_MAPS, environment, learn_step, play

REPORT = HERE / 'report'
EXPERIMENTS = [
    ('Bāzes Q', False, False, False, False),
    ('Samazina epsilon', False, False, True, False),
    ('Vairākas kartes', False, True, True, False),
    ('Papildu pazīmes un atalgojums', True, True, True, True),
]


def train(config, episodes):
    name, extended, multi, decay, shaping = config
    rng = random.Random(42)
    table, scores, snapshots = {}, [], {}
    for i in range(episodes):
        map_name = MAPS[i % len(MAPS)] if multi else MAPS[0]
        env = environment(map_name, 1042+i)
        epsilon = max(.035, .8 * .996**i) if decay else .15
        while not env.done:
            learn_step(env, table, rng, epsilon, extended=extended, shaping=shaping)
        scores.append(env.score)
        if i+1 in (10,100,1000):
            snapshots[i+1] = {k:v[:] for k,v in table.items()}
        if (i+1) % 250 == 0 or i+1 == episodes:
            print(f'{name}: {i+1}/{episodes}, pēdējo 100 vidējais {np.mean(scores[-100:]):.2f}', flush=True)
    # Modeļa izvēle, neizmantojot turnīra seed vai savu karti.
    validation = np.mean([play(m,s,table,extended)[0] for m in MAPS[:3] for s in range(100,110)])
    return dict(name=name, extended=extended, table=table, scores=scores, snapshots=snapshots, validation=float(validation))


def save_plot(fig, filename):
    fig.tight_layout(); fig.savefig(REPORT / filename, dpi=130); plt.close(fig)


def draw_board(ax, view):
    image = np.zeros((view.height,view.width))
    for cell in view.walls: image[cell] = 1
    for cell in view.snake: image[cell] = 2
    image[view.snake[0]] = 3
    if view.food is not None: image[view.food] = 4
    ax.imshow(image,cmap='viridis',vmin=0,vmax=4); ax.axis('off')


def report(results, best):
    REPORT.mkdir(exist_ok=True)
    base = results[0]
    models = [('Nejaušais',None,False), ('Bāzes',base['table'],False), ('Labākais',best['table'],best['extended'])]
    tests = {name:{m:[play(m,s,q,ext) for s in range(42,62)] for m in ALL_MAPS} for name,q,ext in models}
    averages = {name:[float(np.mean([x[0] for x in games[m]])) for m in ALL_MAPS] for name,games in tests.items()}
    print('Gala rezultāti (vidējais ābolu skaits):',flush=True)
    for name, vals in averages.items(): print(name, dict(zip(ALL_MAPS,[round(x,2) for x in vals])),flush=True)
    fig, ax = plt.subplots(figsize=(11,6))
    for result in results:
        scores=result['scores']; w=min(100,len(scores))
        ax.plot(np.arange(1,len(scores)+1),scores,alpha=.12)
        ax.plot(np.arange(w,len(scores)+1),np.convolve(scores,np.ones(w)/w,'valid'),label=result['name'])
    ax.set(xlabel='Spēle',ylabel='Āboli',title='Mācīšanās līkne'); ax.legend(); save_plot(fig,'liknes.png')
    fig, axs = plt.subplots(1,3,figsize=(10,4))
    for ax,n in zip(axs,[10,100,1000]):
        table=best['snapshots'].get(n,best['table']); score,reason,_,view=play(MAPS[0],100,table,best['extended'])
        draw_board(ax,view); ax.set_title(f'{n} spēles: {score} āboli\n{reason}')
    save_plot(fig,'pirms_pec.png')
    x=np.arange(len(ALL_MAPS)); fig,ax=plt.subplots(figsize=(11,5))
    for i,(name,vals) in enumerate(averages.items()): ax.bar(x+(i-1)*.25,vals,.25,label=name)
    ax.set_xticks(x,ALL_MAPS); ax.set_ylabel('Vidēji āboli (20 spēles)'); ax.legend(); save_plot(fig,'salidzinajums.png')
    fig,ax=plt.subplots(figsize=(11,5)); bottom=np.zeros(len(ALL_MAPS))
    for reason in ['Siena','Ķermenis','Riņķošana','Uzvara']:
        vals=np.array([Counter(x[1] for x in tests['Labākais'][m])[reason] for m in ALL_MAPS]); ax.bar(x,vals,bottom=bottom,label=reason); bottom+=vals
    ax.set_xticks(x,ALL_MAPS); ax.set_ylabel('Spēļu skaits'); ax.legend(); save_plot(fig,'naves.png')
    fig,axs=plt.subplots(2,3,figsize=(11,7))
    for ax,m in zip(axs.flat,ALL_MAPS):
        env=environment(m,42); heat=np.zeros((env.height,env.width))
        for _,reason,cell,_ in tests['Labākais'][m]:
            if reason!='Uzvara': heat[cell]+=1
        for cell in env.walls: heat[cell]=np.nan
        cmap=plt.get_cmap('YlOrRd').copy(); cmap.set_bad('#444444')
        im=ax.imshow(heat,cmap=cmap,vmin=0,vmax=max(1,np.nanmax(heat))); ax.set_title(m); ax.axis('off'); fig.colorbar(im,ax=ax,shrink=.7)
    save_plot(fig,'siltumkarte.png')
    rows='\n'.join(f"| {r['name']} | {r['validation']:.2f} | {np.mean(r['scores'][-100:]):.2f} |" for r in results)
    testrows='\n'.join('| '+m+' | '+' | '.join(f'{averages[n][i]:.2f}' for n,_,_ in models)+' |' for i,m in enumerate(ALL_MAPS))
    conclusion=f"Izvēlēts {best['name']}, jo pārbaudes vidējais kartēs 1–3 ir {best['validation']:.2f} āboli. Turnīra sēklas 42–61 izmantotas tikai gala vērtēšanai. Savā kartē treniņš nenotika."
    compare=f"Pirmajās trīs kartēs nejaušais aģents vidēji ieguva {np.mean(averages['Nejaušais'][:3]):.2f}, bāzes aģents {np.mean(averages['Bāzes'][:3]):.2f}, labākais aģents {np.mean(averages['Labākais'][:3]):.2f} ābolus."
    walls=f"Bāzes aģents bez iekšējām sienām ieguva {averages['Bāzes'][0]:.2f}, kartē 2 {averages['Bāzes'][1]:.2f}, kartē 3 {averages['Bāzes'][2]:.2f} ābolus. Tuvākās briesmas ne vienmēr parāda, kā apiet šķērsli tālāk uz priekšu."
    counts=Counter(x[1] for m in ALL_MAPS for x in tests['Labākais'][m] if x[1]!='Uzvara')
    deathtext='Biežākais nāves iemesls: '+(counts.most_common(1)[0][0] if counts else 'nav nāves gadījumu')+'.'
    notes=[('liknes.png','Mācīšanās līkne','Grafiks rāda ābolu skaita svārstības un pēdējo 100 spēļu vidējo katram eksperimentam.'),('pirms_pec.png','Pirms un pēc','Viena pārbaudes spēle pēc 10, 100 un 1000 treniņa spēlēm. Redzams spēles beigu stāvoklis un iegūtie āboli.'),('salidzinajums.png','Aģentu salīdzinājums',compare),('naves.png','Nāves iemesli',deathtext+' Skaits noteikts 20 spēlēs katrā kartē.'),('siltumkarte.png','Nāves vietas','Krāsa rāda pēdējās derīgās galvas šūnas biežumu pirms nāves; pelēkās šūnas ir sienas. Skalas kartēm var atšķirties.')]
    html='<!doctype html><html lang="lv"><meta charset="utf-8"><title>Čūska – Emīls Aivars</title><style>body{font:16px system-ui;max-width:1000px;margin:32px auto;padding:0 16px;color:#21313b}img{max-width:100%}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #bbb}h2{border-bottom:1px solid #ccc}</style><h1>Čūska, kas mācās</h1><p>Emīls Aivars</p><h2>Saturs</h2><ol>'+''.join(f'<li><a href="#att{i}">{escape(title)}</a></li>' for i,(_,title,_) in enumerate(notes,1))+'</ol>'
    html+=f'<h2>Rezultāti</h2><p>{escape(conclusion)} Skat. 1. un 3. att.</p><p>{escape(walls)}</p><table><tr><th>Eksperiments</th><th>Pārbaudes vidējais</th><th>Pēdējās 100 spēles</th></tr>'
    for r in results: html+=f"<tr><td>{escape(r['name'])}</td><td>{r['validation']:.2f}</td><td>{np.mean(r['scores'][-100:]):.2f}</td></tr>"
    html+='</table><h2>Gala pārbaude</h2><table><tr><th>Karte</th><th>Nejaušais</th><th>Bāzes</th><th>Labākais</th></tr>'
    for i,m in enumerate(ALL_MAPS): html+='<tr><td>'+m+'</td>'+''.join(f'<td>{averages[n][i]:.2f}</td>' for n,_,_ in models)+'</tr>'
    html+='</table>'
    for i,(file,title,note) in enumerate(notes,1): html+=f'<section id="att{i}"><h2>{i}. att. {escape(title)}</h2><img src="{file}" alt="{escape(title)}"><p>{escape(note)}</p></section>'
    (REPORT/'report.html').write_text(html+'</html>',encoding='utf-8')
    (HERE/'README.md').write_text(f'''# Čūska, kas mācās – Emīls Aivars

Q-learning ar vārdnīcu, seed=42. Treniņa spēļu sēklas sākas ar 1042. Modeļa izvēlei lietotas sēklas 100–109; gala pārbaudei 42–61. Papildu pazīmes norāda šķērsli divu soļu attālumā. Atalgojuma papildinājums treniņā ir neliela izmaiņa pēc attāluma līdz ābolam; gala spēles vide nav mainīta.

## Eksperimenti
| Modelis | Pārbaudes vidējais (1–3) | Pēdējo 100 treniņu vidējais |
|---|---:|---:|
{rows}

## Gala pārbaude (20 spēles katrā kartē)
| Karte | Nejaušais | Bāzes | Labākais |
|---|---:|---:|---:|
{testrows}

## Secinājumi
{conclusion}
{compare}
{walls}
{deathtext}

[HTML atskaite](report/report.html)

## Palaišana
```bash
python snake/emils_aivars/live.py
python snake/emils_aivars/train.py
```
''',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--episodes',type=int,default=3000); args=parser.parse_args()
    if args.episodes<1000: print('Īsais pārbaudes režīms; pilnajai atskaitei lieto vismaz 1000 spēles.')
    results=[train(cfg,args.episodes) for cfg in EXPERIMENTS]
    best=max(results,key=lambda r:r['validation'])
    print(f"Labākais: {best['name']} ({best['validation']:.2f})",flush=True)
    (HERE/'q_table.json').write_text(json.dumps({'extended':best['extended'],'table':best['table']},separators=(',',':')),encoding='utf-8')
    report(results,best)
    print('Gatavs:',REPORT/'report.html',flush=True)

if __name__=='__main__': main()
