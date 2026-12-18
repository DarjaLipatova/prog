"""Pilna apmācība ar GTSRB, modeļus salīdzina tikai validācijā."""
import argparse
import json
import torch
from common import (HERE, ARTIFACTS, WEIGHTS, HISTORY, set_seed, device, load_frames,
                   prepare, loader, make_model, epoch)

CONFIGS = [
    dict(name="Bāze: 3 Conv", epochs=10),
    dict(name="BatchNorm + Dropout", batchnorm=True, dropout=.25, epochs=14),
    dict(name="+ augmentācija", batchnorm=True, dropout=.25, augmentation=True, epochs=16),
    dict(name="+ ROI izgriešana", batchnorm=True, dropout=.25, augmentation=True, crop=True, epochs=18),
    dict(name="Dziļāks CNN + ROI", batchnorm=True, dropout=.30, augmentation=True, crop=True, deep=True, epochs=24),
]


def fit(cfg, train_data, val_data, dev, max_epochs=None):
    set_seed()
    model=make_model(cfg).to(dev)
    train_loader=loader(train_data,128,True)
    val_loader=loader(val_data,256)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",factor=.5,patience=3)
    history=[]; best_acc=-1.; best_epoch=0; best_state=None
    for i in range(1,(max_epochs or cfg["epochs"])+1):
        tl,ta=epoch(model,train_loader,dev,optimizer,cfg.get("augmentation",False))
        vl,va=epoch(model,val_loader,dev)
        history.append(dict(epoch=i,train_loss=tl,train_acc=ta,val_loss=vl,val_acc=va))
        scheduler.step(va)
        if va>best_acc:
            best_acc,best_epoch=va,i
            best_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        print(f"{cfg['name']} | epoha {i}: loss {tl:.4f}, train {ta:.2%}, val {va:.2%}",flush=True)
    metadata=dict(config=cfg,best_val=best_acc,best_epoch=best_epoch,history=history)
    return metadata,best_state


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=None,help="Pēc izvēles vienāds epohu skaits visiem eksperimentiņiem")
    args=parser.parse_args()
    if args.epochs is not None and args.epochs<1: parser.error("epohu skaitam jābūt pozitīvam")
    ARTIFACTS.mkdir(exist_ok=True)
    set_seed(); dev=device()
    train,val,_test,folder,names=load_frames()
    print(f"Ierīce: {dev}; treniņš: {len(train)}, validācija: {len(val)}",flush=True)
    results=[]; winner=None; top=-1.; prepared={}
    for cfg in CONFIGS:
        crop=cfg.get("crop",False)
        if crop not in prepared:
            prepared[crop]=(prepare(train,folder,crop),prepare(val,folder,crop))
        record,weights=fit(cfg,*prepared[crop],dev,args.epochs)
        results.append(record)
        if record["best_val"]>top:
            top=record["best_val"]; winner=record
            torch.save({"config":cfg,"state_dict":weights,"best_epoch":record["best_epoch"]},WEIGHTS)
        HISTORY.write_text(json.dumps({"seed":42,"experiments":results,"winner":winner,
                           "complete":len(results)==len(CONFIGS),"train_count":len(train),"val_count":len(val)},ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Uzvarētājs pēc validācijas: {winner['config']['name']}; {top:.2%}")
    print("Gatavs. Palaid evaluate.py. Testa kopa apmācībā netika vērtēta.")


if __name__=="__main__":
    main()
