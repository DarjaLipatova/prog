"""Ātra CNN apmācība ar dzīvu grafisko logu. Palaiž bez argumentiem."""
import queue
import threading
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import numpy as np

def worker(out, stopped):
    try:
        # Importi un datu ielāde fonā, lai logs atvērtos nekavējoties.
        import torch
        from common import set_seed,device,load_frames,prepare,loader,make_model,epoch
        set_seed(); dev=device()
        train,val,_test,folder,names=load_frames()
        if stopped.is_set(): return
        training=prepare(train.iloc[::8],folder)
        validation=prepare(val.iloc[::4],folder)
        rng=np.random.default_rng(42)
        idx=rng.choice(len(validation),9,replace=False)
        fixed_x,fixed_y=validation.tensors[0][idx],validation.tensors[1][idx]
        model=make_model({"batchnorm":True,"dropout":.2}).to(dev)
        optim=torch.optim.Adam(model.parameters(),lr=.002)
        out.put(("ready",len(training),str(dev)))
        for ep in range(1,4):
            if stopped.is_set(): return
            tl,ta=epoch(model,loader(training,128,True),dev,optim,True,
                        lambda step,total,loss:out.put(("batch",ep,step,total,loss)))
            vl,va=epoch(model,loader(validation,256),dev)
            model.eval()
            with torch.no_grad():
                prob=model(fixed_x.to(dev,dtype=torch.float32)/255.).softmax(1).cpu()
            confidence,pred=prob.max(1)
            out.put(("epoch",ep,tl,vl,va,fixed_x.permute(0,2,3,1).numpy(),
                       fixed_y.numpy(),pred.numpy(),confidence.numpy(),names))
        out.put(("done",))
    except Exception as exc:
        out.put(("error",str(exc)))


class App:
    def __init__(self,root):
        self.root=root; self.out=queue.Queue(); self.stopped=threading.Event()
        self.history=[]; self.images=[]
        root.title("Sabīne — GTSRB CNN tiešraide"); root.geometry("1000x720")
        root.protocol("WM_DELETE_WINDOW",self.close)
        ttk.Label(root,text="Ceļa zīmju atpazīšana",font=("Segoe UI",22,"bold")).pack(pady=(15,5))
        self.status=ttk.Label(root,text="Sagatavo datus. Pirmajā reizē iespējama lejupielāde…")
        self.status.pack(pady=5)
        self.progress=ttk.Progressbar(root,length=600); self.progress.pack(pady=8)
        row=ttk.Frame(root); row.pack(fill="both",expand=True,padx=15,pady=10)
        self.graph=tk.Canvas(row,bg="white",width=480,height=530,highlightthickness=0)
        self.graph.pack(side="left",fill="both",expand=True,padx=(0,12))
        self.grid=tk.Canvas(row,bg="#f0f3f4",width=460,height=530,highlightthickness=0)
        self.grid.pack(side="left",fill="both",expand=True)
        self.draw_graph()
        ttk.Label(root,text="Ātra demonstrācija: katrs 8. treniņa attēls; testa kopa netiek lietota.").pack(pady=8)
        threading.Thread(target=worker,args=(self.out,self.stopped),daemon=True).start()
        root.after(100,self.poll)

    def close(self):
        self.stopped.set(); self.root.destroy()

    def poll(self):
        try:
            while True:
                msg=self.out.get_nowait(); kind=msg[0]
                if kind=="ready":
                    self.status.config(text=f"Treniņš: {msg[1]} attēli · {msg[2]}")
                elif kind=="batch":
                    _,ep,step,total,loss=msg
                    self.progress.configure(maximum=total,value=step)
                    self.status.config(text=f"Epoha {ep}/3 · solis {step}/{total} · loss {loss:.3f}")
                elif kind=="epoch":
                    _,ep,tl,vl,va,imgs,ys,ps,cs,names=msg
                    self.history.append((ep,tl,vl,va))
                    self.status.config(text=f"Epoha {ep}/3 · validācijas precizitāte {va:.1%}")
                    self.draw_graph(); self.draw_samples(imgs,ys,ps,cs,names)
                elif kind=="done":
                    self.status.config(text="Demonstrācija pabeigta. Pilnajai analīzei palaid train.py un evaluate.py.")
                elif kind=="error":
                    self.status.config(text="Kļūda: "+msg[1]); print(msg[1],flush=True)
        except queue.Empty: pass
        self.root.after(100,self.poll)

    def draw_graph(self):
        g=self.graph; g.delete("all")
        for idx,(title,series,maxy) in enumerate([
            ("Loss",[(r[1],r[2]) for r in self.history],max([1]+[max(r[1],r[2]) for r in self.history])),
            ("Validācijas accuracy",[(r[3],) for r in self.history],1)]):
            top=35+idx*245; bottom=top+185; left=55; right=440
            g.create_text(240,top-12,text=title,font=("Segoe UI",13,"bold"))
            g.create_line(left,top,left,bottom,right,bottom,fill="#9aafb5")
            g.create_text(left-8,top,text=f"{maxy:.1f}",anchor="e")
            g.create_text(left-8,bottom,text="0",anchor="e")
            for j in range(len(series[0]) if series else 0):
                points=[]
                for i,row in enumerate(series):
                    x=left+(right-left)*i/2; y=bottom-185*row[j]/maxy
                    points.extend((x,y)); g.create_oval(x-3,y-3,x+3,y+3,fill=("#2476b9","#e68a40")[j],outline="")
                if len(points)>=4: g.create_line(*points,fill=("#2476b9","#e68a40")[j],width=2)
            for i in range(3): g.create_text(left+(right-left)*i/2,bottom+16,text=str(i+1))
        g.create_text(240,244,text="Zils: treniņš · oranžs: validācija",fill="#52656a")

    def draw_samples(self,imgs,ys,ps,cs,names):
        g=self.grid;g.delete("all");self.images=[]
        for i,img in enumerate(imgs):
            r,c=divmod(i,3);x=12+c*147;y=12+r*174
            color="#2a9858" if ys[i]==ps[i] else "#d44d4d"
            pic=ImageTk.PhotoImage(Image.fromarray(img).resize((108,108)))
            self.images.append(pic)
            g.create_rectangle(x,y,x+114,y+114,outline=color,width=3)
            g.create_image(x+57,y+57,image=pic)
            g.create_text(x+57,y+125,text=f"{int(ps[i])}: {names[int(ps[i])][:18]}",font=("Segoe UI",8))
            g.create_text(x+57,y+140,text=f"{cs[i]:.0%} · īstā klase {ys[i]}",font=("Segoe UI",8))


if __name__=="__main__":
    root=tk.Tk();App(root);root.mainloop()
