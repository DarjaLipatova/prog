"""Animēta apmācība. Palaid bez argumentiem: python live.py."""
import tkinter as tk
from tkinter import ttk
from time import perf_counter
from agent import Learner, SnakeEnv, epsilon, TRAIN_START, MAX_STEPS, OWN_MAP
from snake_env import map_names


class Live:
    def __init__(self, root):
        self.root=root
        root.title("Sabīne — Čūska, kas mācās")
        root.geometry("1000x650")
        root.configure(bg="#edf3ee")
        ttk.Label(root,text="Čūska, kas mācās · Q-learning",font=("Segoe UI",18,"bold")).pack(pady=12)
        top=ttk.Frame(root); top.pack(fill="x",padx=20)
        ttk.Label(top,text="Karte").pack(side="left")
        maps=map_names()
        if not maps: raise RuntimeError("Mapē snake/maps nav karšu.")
        self.map=tk.StringVar(value="karte_1" if "karte_1" in maps else maps[0])
        maps=maps+["Sava karte"]
        combo=ttk.Combobox(top,textvariable=self.map,values=maps,state="readonly",width=18)
        combo.pack(side="left",padx=10); combo.bind("<<ComboboxSelected>>",lambda e:self.restart())
        ttk.Label(top,text="Ātrums (soļi sekundē)").pack(side="left")
        self.speed=tk.StringVar(value="80")
        ttk.Combobox(top,textvariable=self.speed,values=("5","20","80","300","1000","5000"),state="readonly",width=8).pack(side="left",padx=10)
        self.button=ttk.Button(top,text="Pauze",command=self.pause); self.button.pack(side="left",padx=8)
        ttk.Button(top,text="Sākt no jauna",command=self.restart).pack(side="left")
        self.status=ttk.Label(root,font=("Segoe UI",11)); self.status.pack(pady=10)
        area=ttk.Frame(root); area.pack(fill="both",expand=True,padx=20,pady=(0,20))
        self.board=tk.Canvas(area,bg="#f6faf6",highlightthickness=0,width=470,height=470)
        self.board.pack(side="left",fill="both",expand=True,padx=(0,8))
        self.chart=tk.Canvas(area,bg="#ffffff",highlightthickness=0,width=470,height=470)
        self.chart.pack(side="left",fill="both",expand=True)
        self.running=True
        self.restart()
        self.root.after(30,self.tick)

    def restart(self):
        self.model=Learner(kind="relative",alpha=.25,gamma=.95,decay=.65,shaping=.35)
        self.ep=1; self.history=[]; self.best=0; self.steps=0; self.credit=0.
        self.env=SnakeEnv(OWN_MAP if self.map.get()=="Sava karte" else self.map.get(),seed=TRAIN_START+self.ep)
        self.running=True; self.button.config(text="Pauze")
        self.draw()

    def pause(self):
        self.running=not self.running
        self.button.config(text="Pauze" if self.running else "Turpināt")

    def step(self):
        before=self.env.view()
        eps=epsilon(self.ep,1000,self.model.decay)
        action=self.model.act(before,eps,True)
        after,reward,done=self.env.step(action)
        self.model.learn(before,action,reward,after,done)
        self.steps+=1
        if done or self.steps>=MAX_STEPS:
            self.history.append(self.env.score)
            self.best=max(self.best,self.env.score)
            if self.ep>=1000:
                self.running=False; self.button.config(text="Pabeigts"); return
            self.ep+=1; self.steps=0
            self.env=SnakeEnv(OWN_MAP if self.map.get()=="Sava karte" else self.map.get(),seed=TRAIN_START+self.ep)

    def tick(self):
        now=perf_counter()
        if self.running and len(self.history)<1000:
            self.credit+=int(self.speed.get())*.03
            count=int(self.credit); self.credit-=count
            for _ in range(count):
                self.step()
                if not self.running or perf_counter()-now>.025: break
            self.draw()
        self.root.after(30,self.tick)

    def draw(self):
        v=self.env.view()
        eps=epsilon(self.ep,1000,self.model.decay)
        self.status.config(text=f"Spēle {self.ep}/1000   |   ε = {eps:.3f}   |   Āboli: {self.env.score}   |   Labākais rezultāts: {max(self.best,self.env.score)}")
        c=self.board; c.delete("all")
        w=max(c.winfo_width(),450); h=max(c.winfo_height(),450)
        size=min((w-24)/v.width,(h-24)/v.height); x=(w-size*v.width)/2; y=(h-size*v.height)/2
        for r in range(v.height):
            for col in range(v.width):
                fill="#52636c" if (r,col) in v.walls else "#e1eee3"
                c.create_rectangle(x+col*size,y+r*size,x+(col+1)*size,y+(r+1)*size,fill=fill,outline="#f7faf6")
        for i,(r,col) in enumerate(v.snake):
            c.create_rectangle(x+col*size+1,y+r*size+1,x+(col+1)*size-1,y+(r+1)*size-1,fill="#166b43" if i==0 else "#5bad71",outline="")
        if v.food:
            r,col=v.food; c.create_oval(x+col*size+3,y+r*size+3,x+(col+1)*size-3,y+(r+1)*size-3,fill="#d94a42",outline="")
        g=self.chart; g.delete("all")
        w=max(g.winfo_width(),440); h=max(g.winfo_height(),430)
        g.create_text(w/2,24,text="Mācīšanās līkne",font=("Segoe UI",14,"bold"),fill="#234637")
        left,top,right,bottom=40,55,w-20,h-50
        g.create_line(left,top,left,bottom,right,bottom,fill="#71897d",width=1)
        g.create_text(w/2,h-15,text="Spēles numurs")
        if self.history:
            maximum=max(1,max(self.history)); n=max(1,len(self.history)-1)
            for i,val in enumerate(self.history):
                xx=left+(right-left)*i/n; yy=bottom-(bottom-top)*val/maximum
                g.create_oval(xx-1,yy-1,xx+1,yy+1,fill="#a9cdb2",outline="")
            means=[sum(self.history[max(0,i-49):i+1])/len(self.history[max(0,i-49):i+1]) for i in range(len(self.history))]
            if len(means)>1:
                points=[coord for i,val in enumerate(means) for coord in (left+(right-left)*i/n,bottom-(bottom-top)*val/maximum)]
                g.create_line(*points,fill="#166b43",width=2)
            g.create_text(left-12,top,text=str(maximum)); g.create_text(left-12,bottom,text="0")
        g.create_text(w/2,43,text="Punkti: āboli katrā spēlē · līnija: 50 spēļu vidējais",fill="#456857",font=("Segoe UI",9))


if __name__=="__main__":
    root=tk.Tk(); Live(root); root.mainloop()
