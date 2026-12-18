"""Pilns treniņš, neatkarīga vērtēšana un HTML atskaite."""
import argparse
import random
import numpy as np
from agent import (HERE, OWN_MAP, SEED, TRAIN_START, VALID_START, EVAL_START,
                             Learner, SnakeEnv, game, epsilon, save_table, ACTIONS)
from snake_env import map_names

REPORT = HERE / "report"
from report import write_report

def mean(values):
    return float(np.mean(values)) if values else 0.

def evaluate(model, maps, start=EVAL_START, n=20):
    out = {}
    for key in maps:
        rows = []
        for seed in range(start, start+n):
            rng = random.Random(seed)
            act = model.act if model is not None else lambda v: rng.choice(ACTIONS)
            rows.append(game(key, seed, act))
        out[key] = rows
    return out

def metrics(results):
    return {k:mean([r[0] for r in rows]) for k,rows in results.items()}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1600)
    parser.add_argument("--demo-label", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.episodes < 1000:
        parser.error("vajag vismaz 1000 spēles katram eksperimentam")
    REPORT.mkdir(exist_ok=True)
    maps = [m for m in map_names() if m in ("karte_1","karte_2","karte_3","karte_4","karte_5")]
    if not all(m in maps for m in ("karte_1","karte_2","karte_3")):
        raise SystemExit("Trūkst kopīgo karšu karte_1, karte_2, karte_3 mapē snake/maps.")
    evaluation_maps = maps + [OWN_MAP]
    target_maps = ["karte_1","karte_2","karte_3"]
    experiments = [
        ("Bāze", dict(kind="basic", alpha=.15, gamma=.90, decay=.8), ["karte_1"]),
        ("Parametri", dict(kind="basic", alpha=.25, gamma=.95, decay=.55), ["karte_1"]),
        ("Relatīvas pazīmes", dict(kind="relative", alpha=.25, gamma=.95, decay=.55), ["karte_1"]),
        ("Vairākas kartes", dict(kind="relative", alpha=.25, gamma=.95, decay=.55), target_maps),
        ("Atalgojuma papildinājums", dict(kind="relative", alpha=.25, gamma=.95, decay=.55, shaping=.35), target_maps),
        ("Brīvās izejas", dict(kind="exits", alpha=.2, gamma=.95, decay=.60, shaping=.12), target_maps),
    ]
    models, curves, snapshots, valid_scores = {}, {}, {}, {}
    for name, config, training_maps in experiments:
        learner = Learner(**config)
        scores, pictures = [], []
        print("Treniņš:", name, flush=True)
        for ep in range(1,args.episodes+1):
            key = training_maps[(ep-1)%len(training_maps)]
            eps = epsilon(ep,args.episodes,learner.decay)
            value, *_ = game(key, TRAIN_START+ep, lambda v: learner.act(v,eps,True), learner)
            scores.append(value)
            if ep in (10,100,1000):
                score, _, _, view = game("karte_1", VALID_START+100, learner.act,capture=True)
                pictures.append((ep,score,view))
            if ep%500==0:
                print(f"  {ep}: pēdējo 50 vidēji {mean(scores[-50:]):.2f}", flush=True)
        models[name],curves[name],snapshots[name] = learner,scores,pictures
        val = metrics(evaluate(learner,target_maps,VALID_START,12))
        valid_scores[name] = mean(list(val.values()))
        print(f"  Validācija: {valid_scores[name]:.2f}",flush=True)
    best = max(valid_scores,key=valid_scores.get)
    save_table(models[best])
    policies = {"Nejaušais":None, "Bāze":models["Bāze"], "Labākais: "+best:models[best]}
    evaluated = {n:evaluate(m,evaluation_maps) for n,m in policies.items()}
    avg = {n:metrics(res) for n,res in evaluated.items()}
    write_report(args, policies, evaluated, avg, evaluation_maps, target_maps, best, curves, snapshots, valid_scores, experiments)

if __name__=="__main__":
    main()
