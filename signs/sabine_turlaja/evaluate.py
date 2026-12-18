"""Neatkarīgs testa vērtējums un automātiska GTSRB atskaite — Sabīne Turlaja."""
import json
import html
import textwrap
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

HERE=Path(__file__).resolve().parent
REPORT=HERE/"report"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})


def save(fig,name):
    fig.tight_layout()
    fig.savefig(REPORT/name,dpi=140,bbox_inches="tight")
    plt.close(fig)


def curve_plot(record):
    hist=record["history"]; e=[r["epoch"] for r in hist]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    # Divas epohas pēc kārtas, kad validācijas loss aug un treniņa loss krītas.
    over=None
    for i in range(2,len(hist)):
        if all(hist[j]["val_loss"]>hist[j-1]["val_loss"] and
               hist[j]["train_loss"]<hist[j-1]["train_loss"] for j in (i-1,i)):
            over=hist[i-1]["epoch"]; break
    for ax,key,title in zip(axes,("loss","acc"),("Loss","Precizitāte")):
        ax.plot(e,[r["train_"+key] for r in hist],label="Treniņš",color="#2979a9")
        ax.plot(e,[r["val_"+key] for r in hist],label="Validācija",color="#da8752")
        ax.axvline(record["best_epoch"],color="#3a9470",linestyle="--",label="Labākā epoha")
        if over: ax.axvline(over,color="#bf4c51",linestyle=":",label="Pārmācīšanās pazīme")
        ax.set(title=title,xlabel="Epoha"); ax.legend(fontsize=8);ax.grid(alpha=.2)
    save(fig,"training_curves.png")
    return (f"Iespējama pārmācīšanās no {over}. epohas: divas reizes aug validācijas loss un krītas treniņa loss."
            if over else "Izvēlētais divu secīgu epohu pārmācīšanās kritērijs nav konstatēts.")


def exploration(train, val, folder, names, image_reader):
    import pandas as pd
    full=pd.concat([train,val],ignore_index=True)
    counts=full["ClassId"].value_counts().reindex(range(43),fill_value=0)
    fig,ax=plt.subplots(figsize=(13,4))
    ax.bar(range(43),counts,color="#51849e");ax.set_xticks(range(43));ax.set(xlabel="Klases ID",ylabel="Treniņa attēlu skaits")
    save(fig,"class_counts.png")
    # Divi attēli no katras klases.
    rng=np.random.default_rng(42)
    fig,axes=plt.subplots(11,8,figsize=(13,16))
    for cl in range(43):
        rows=full[full["ClassId"]==cl]
        for j in range(2):
            ax=axes.flat[2*cl+j]; ax.axis("off")
            if len(rows):
                row=rows.iloc[int(rng.integers(len(rows)))]
                ax.imshow(image_reader(row,folder));ax.set_title(f"{cl}: {names[cl][:15]}",fontsize=7)
    for ax in axes.flat[86:]:ax.axis("off")
    save(fig,"class_examples.png")
    return f"Mazākā klase: {int(counts.min())}, lielākā: {int(counts.max())} attēli; klases nav līdzsvarotas."


def prediction_plot(images,ys,probs,names,extra=None):
    rng=np.random.default_rng(42)
    conf=probs.max(1); pred=probs.argmax(1)
    wrong=np.flatnonzero(pred!=ys)
    errors=wrong[np.argsort(-conf[wrong])][:3]
    indices=list(map(int,errors))
    chosen=[i for i in rng.permutation(len(ys)) if i not in indices]
    indices+=list(map(int,chosen[:13-len(indices)]))
    rows=[(images[i],int(ys[i]),probs[i],"Testa attēls") for i in indices]
    if extra: rows.extend(extra)
    fig,axes=plt.subplots(4,4,figsize=(13,15))
    for ax in axes.flat:ax.axis("off")
    for ax,(img,truth,p,tag) in zip(axes.flat,rows):
        top=np.argsort(p)[-2:][::-1];best=int(top[0]); color="#269253" if best==truth else "#c64141"
        ax.imshow(img)
        ax.add_patch(plt.Rectangle((-.5,-.5),img.shape[1],img.shape[0],fill=False,edgecolor=color,linewidth=5))
        desc=f"{names[best]}: {p[best]:.0%}\n{names[int(top[1])]}: {p[int(top[1])]:.0%}"
        ax.set_title(f"{tag}\nĪstā: {truth} {names[truth][:20]}",fontsize=9)
        ax.text(.5,-.055,desc,ha="center",va="top",transform=ax.transAxes,fontsize=8,color=color)
    fig.subplots_adjust(hspace=.75,wspace=.25)
    fig.savefig(REPORT/"predictions.png",dpi=140,bbox_inches="tight");plt.close(fig)
    return errors


def quality(img):
    gray=img.astype(float).mean(2)/255.
    sharp=(np.abs(np.diff(gray,axis=0)).mean()+np.abs(np.diff(gray,axis=1)).mean())/2
    return float(gray.mean()),float(sharp)


def error_details(images,ys,probs,names,errors):
    if not len(errors):
        return ["Kļūdu testa kopā nebija."]
    stats=np.array([quality(img) for img in images])
    light_limit,sharp_limit=np.quantile(stats,.2,axis=0)
    fig,axes=plt.subplots(1,len(errors),figsize=(4*len(errors),4),squeeze=False)
    notes=[]
    for ax,i in zip(axes.flat,errors):
        true=int(ys[i]);pred=int(probs[i].argmax());conf=float(probs[i,pred])
        light,sharp=stats[i]
        cues=[]
        if light<=light_limit:cues.append("attēlam ir zems vidējais spilgtums")
        if sharp<=sharp_limit:cues.append("vājš malu kontrasts, iespējams izplūdums")
        if not cues:cues.append("iespējama vizuāla zīmju līdzība vai fona ietekme")
        text=f"Īstā: {names[true]}; prognoze: {names[pred]} ({conf:.1%}). Novērojums: {', '.join(cues)}. Tas ir iespējamais, nevis pierādīts kļūdas iemesls."
        notes.append(text)
        ax.imshow(images[i]);ax.axis("off");ax.set_title(textwrap.fill(f"{names[true]} → {names[pred]} ({conf:.1%})",35),fontsize=10,color="#ac3030")
    save(fig,"top_errors.png")
    return notes


def feature_plot(img,activations):
    # ReLU aktivācijas, nevis filtru svaru matricas.
    maps=np.maximum(activations,0); ranked=np.argsort(maps.std(axis=(1,2)))[-8:][::-1]
    fig,axes=plt.subplots(3,3,figsize=(8,8))
    axes.flat[0].imshow(img);axes.flat[0].set_title("Ievades zīme");axes.flat[0].axis("off")
    for ax,k in zip(list(axes.flat)[1:],ranked):
        ax.imshow(maps[k],cmap="gray");ax.set_title(f"Filtrs {k+1}");ax.axis("off")
    save(fig,"feature_maps.png")
    gray=img.astype(float).mean(2)/255.
    gy,gx=np.gradient(gray); edge=np.hypot(gx,gy)
    def corr(x,y):
        x=x.ravel();y=y.ravel()
        return float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else 0.
    edge_corr=[corr(maps[k],edge) for k in ranked]
    bright_corr=[corr(maps[k],gray) for k in ranked]
    a=int(np.argmax(np.abs(edge_corr))); b=int(np.argmax(np.abs(bright_corr)))
    return (f"Attēlotas astoņas kanālu aktivācijas ar lielāko mainību. "
            f"Filtra {ranked[a]+1} sakarība ar malu stiprumu r={edge_corr[a]:+.2f}; "
            f"filtra {ranked[b]+1} sakarība ar gaišumu r={bright_corr[b]:+.2f}. "
            "Šis ir viena attēla novērojums, nevis universāls filtra darbības pierādījums.")


def generate_report(history,train,val,folder,names,image_reader,images,ys,probs,activations,extra):
    REPORT.mkdir(exist_ok=True)
    winner=history["winner"]; pred=probs.argmax(1)
    acc=accuracy_score(ys,pred)
    f1=f1_score(ys,pred,labels=list(range(43)),average="macro",zero_division=0)
    count_note=exploration(train,val,folder,names,image_reader)
    over_note=curve_plot(winner)
    errors=prediction_plot(images,ys,probs,names,extra)
    cm=confusion_matrix(ys,pred,labels=range(43))
    fig,ax=plt.subplots(figsize=(12,10));im=ax.imshow(cm,cmap="Blues",aspect="equal")
    fig.colorbar(im,ax=ax,label="Attēlu skaits")
    ax.set_xticks(range(43),[str(i) for i in range(43)],fontsize=7);ax.set_yticks(range(43),[str(i) for i in range(43)],fontsize=7)
    ax.set(xlabel="Prognozētās klases ID",ylabel="Patiesās klases ID",title="Kļūdu matrica — 43×43")
    save(fig,"confusion_matrix.png")
    pairs=cm.copy();np.fill_diagonal(pairs,0)
    ranking=np.argsort(pairs.ravel())[::-1]
    twins=[]
    for j in ranking:
        a,b=divmod(int(j),43)
        if not pairs[a,b] or len(twins)==3:break
        twins.append(f"{names[a]} → {names[b]} ({pairs[a,b]})")
    twins_note="Biežākie sajaukumi: "+("; ".join(twins) if twins else "nav kļūdu")+"."
    filter_note=feature_plot(images[0],activations)
    error_notes=error_details(images,ys,probs,names,errors)
    exps=history["experiments"]
    fig,ax=plt.subplots(figsize=(10,4))
    ax.barh([r["config"]["name"] for r in exps],[r["best_val"] for r in exps],color="#4d8c83")
    ax.set_xlim(0,1);ax.invert_yaxis();ax.set_xlabel("Labākā validācijas accuracy")
    ax.axvline(.95,color="#a65742",linestyle="--")
    save(fig,"experiments.png")
    figures=[
        ("class_examples.png","Klašu piemēri","Divi piemēri no katras no 43 klasēm."),
        ("class_counts.png","Klašu lielums",count_note),
        ("experiments.png","Eksperimentu salīdzinājums",f"Labākais pēc validācijas: {winner['config']['name']} ({winner['best_val']:.2%})."),
        ("training_curves.png","Treniņa līknes",over_note),
        ("predictions.png","Testa zīmju minēšanas režģis","Zaļš ir pareiza prognoze; sarkans — kļūda. Trīs īpaši marķēti pārveidotie attēli ir papildu stresa pārbaude un neietilpst testa metrikās."),
        ("confusion_matrix.png","Kļūdu matrica",twins_note),
        ("feature_maps.png","Filtru redze",filter_note)]
    if len(errors):figures.append(("top_errors.png","Pārliecinātākās kļūdas"," ".join(error_notes)))
    nav="".join(f'<li><a href="#fig{i}">{i}. {html.escape(title)}</a></li>' for i,(_,title,_) in enumerate(figures,1))
    body="".join(f'<section id="fig{i}"><h2>{i}. {html.escape(title)}</h2><img src="{file}" alt="{html.escape(title)}"><p>{html.escape(note)}</p></section>' for i,(file,title,note) in enumerate(figures,1))
    rows="".join(f"<tr><td>{html.escape(r['config']['name'])}</td><td>{len(r['history'])}</td><td>{r['best_epoch']}</td><td>{r['best_val']:.2%}</td></tr>" for r in exps)
    status="sasniegts" if acc>=.95 else "nav sasniegts"
    page=f"""<!doctype html><html lang="lv"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GTSRB — Sabīne Turlaja</title><style>body{{background:#f3f6f7;color:#233a45;font:16px/1.6 system-ui;margin:0}}
main{{max-width:1020px;margin:35px auto;padding:18px}}header,section{{background:white;border:1px solid #d5e0e5;border-radius:10px;padding:24px;margin:12px 0}}
h1{{font-size:36px;margin:0}}img{{display:block;max-width:100%;margin:auto}}a{{color:#236c96}}table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #d5e0e5;padding:10px;text-align:left}}th{{background:#eef4f7}}</style>
<main><header><h1>Ceļa zīmju atpazīšana</h1><p>Sabīne Turlaja · GTSRB · CNN</p>
<p>Testa accuracy: <b>{acc:.2%}</b> · Macro F1: <b>{f1:.2%}</b> · 95% mērķis: {status}.</p>
<p>Treniņš: {len(train)}, validācija: {len(val)}, tests: {len(ys)}. Modelis izvēlēts validācijā (3. att.), tests izmantots tikai gala vērtēšanā (5.–6. att.).</p></header>
<section><h2>Saturs</h2><ol>{nav}</ol></section><section><h2>Eksperimentu tabula</h2><table><tr><th>Modelis</th><th>Epohas</th><th>Labākā epoha</th><th>Validācijas accuracy</th></tr>{rows}</table></section>{body}</main></html>"""
    (REPORT/"report.html").write_text(page,encoding="utf-8")
    (REPORT/"results.json").write_text(json.dumps({"test_accuracy":acc,"macro_f1":f1,"test_count":len(ys),
              "winner":winner["config"]["name"],"top_confusions":twins,"errors":error_notes},ensure_ascii=False,indent=2),encoding="utf-8")
    table="| Eksperiments | Epohas | Labākā epoha | Validācijas accuracy |\n|---|---:|---:|---:|\n"+"\n".join(f"| {r['config']['name']} | {len(r['history'])} | {r['best_epoch']} | {r['best_val']:.2%} |" for r in exps)
    startup= (HERE/"README.md").read_text(encoding="utf-8").split("<!-- RESULTS -->")[0].rstrip()
    (HERE/"README.md").write_text(startup+"\n\n<!-- RESULTS -->\n"+
        f"## Faktiskie rezultāti\n\n{table}\n\nTesta accuracy: **{acc:.2%}**, macro F1: **{f1:.2%}**; 95% mērķis {status}.\n\n"
        f"{over_note}\n\n{twins_note}\n\n## Kļūdu analīze\n"+ "\n".join("- "+n for n in error_notes)+
        "\n\n## Grafiskā atskaite\n[Atvērt report.html](report/report.html)\n",encoding="utf-8")
    print(f"Testa accuracy: {acc:.2%}; Macro F1: {f1:.2%}; atskaite {REPORT/'report.html'}")


def main():
    import torch
    from common import (WEIGHTS,HISTORY,set_seed,device,load_frames,prepare,loader,make_model,image_from_row)
    if not WEIGHTS.exists() or not HISTORY.exists():
        raise SystemExit("Vispirms palaid train.py, lai iegūtu iemācītos svarus.")
    set_seed();dev=device()
    train,val,test,folder,names=load_frames()
    history=json.loads(HISTORY.read_text(encoding="utf-8"))
    if not history.get("complete"):
        raise SystemExit("Visi eksperimenti vēl nav pabeigti. Palaid train.py līdz galam.")
    checkpoint=torch.load(WEIGHTS,map_location="cpu",weights_only=True)
    cfg=checkpoint["config"];model=make_model(cfg).to(dev)
    model.load_state_dict(checkpoint["state_dict"]);model.eval()
    test_data=prepare(test,folder,cfg.get("crop",False));proba=[]
    with torch.no_grad():
        for x,_ in loader(test_data,256):
            proba.append(model(x.to(dev,dtype=torch.float32)/255.).softmax(1).cpu().numpy())
        x,y=test_data.tensors
        images=x.permute(0,2,3,1).numpy();ys=y.numpy()
        activation=model.features[0](x[:1].to(dev,dtype=torch.float32)/255.)[0].cpu().numpy()
        rng=np.random.default_rng(42)
        extra=[]
        for i,tag in zip(rng.choice(len(images),3,replace=False),("Izpludināts","Tumšs","Slīps +12°")):
            im=Image.fromarray(images[i])
            if tag=="Izpludināts":im=im.filter(ImageFilter.GaussianBlur(1.3))
            elif tag=="Tumšs":im=ImageEnhance.Brightness(im).enhance(.50)
            else:im=im.rotate(12,resample=Image.Resampling.BILINEAR)
            arr=np.array(im)
            sample=torch.from_numpy(arr).permute(2,0,1).unsqueeze(0).to(dev,dtype=torch.float32)/255.
            p=model(sample).softmax(1)[0].cpu().numpy()
            extra.append((arr,int(ys[i]),p,tag+" (papildu)"))
    generate_report(history,train,val,folder,names,image_from_row,images,ys,np.concatenate(proba),activation,extra)


if __name__=="__main__":
    main()
