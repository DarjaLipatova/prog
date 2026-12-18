"""LIFE / LAB — 64 × 40 interaktīva Konveja šūnu simulācija."""
from collections import deque
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

from life import World, WIDTH, HEIGHT, inside, random_board

HERE = Path(__file__).resolve().parent
BG, PANEL, BUTTON = "#080e18", "#101825", "#182433"
BOARD, GRID, BORDER = "#0a121d", "#142030", "#223044"
TEXT, DIM, MINT, BLUE = "#e3eef8", "#86a2bb", "#57ffca", "#43bff0"
FAV = ["glider", "blinker", "R-pentomino", "beacon", "beehive", "boat", "loaf",
       "toad", "pulsar", "pentadecathlon", "acorn", "diehard", "Gosper glider gun",
       "60P5H2V0", "101", "119P4H1V0"]
DATA = json.loads((HERE / "lexicon.json").read_text(encoding="utf-8"))
NAMES = FAV + sorted(set(DATA) - set(FAV), key=str.casefold)
COUNTS = {name: "".join(rows).count("O") for name, rows in DATA.items()}
X, Y, CELL = 25, 135, 14


def title(name):
    return name[0].upper() + name[1:]


def cells_for(name):
    rows = DATA[name]
    x0 = (WIDTH - max(map(len, rows))) // 2
    y0 = (HEIGHT - len(rows)) // 2
    return {(x0+x, y0+y): 1 for y, row in enumerate(rows)
            for x, char in enumerate(row) if char == "O"}


class Lab:
    def __init__(self, root):
        self.root = root
        root.title("LIFE LAB | Game of Life")
        root.geometry(f"{min(1236,root.winfo_screenwidth()-40)}x{min(765,root.winfo_screenheight()-95)}")
        root.minsize(800, 505)
        self.c = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.c.pack(fill="both", expand=True)
        self.s = 1
        self.ox = self.oy = 0
        self.world = World(cells_for("101"), wrap=False)
        self.speed = 31
        self.running = False
        self.timer = None
        self.grid = self.edit = self.trails = True
        self.ghosts = {}
        self.items = {}
        self.pop = deque([len(self.world.cells)], maxlen=180)
        # Attēlā redzamā 101 fāze un īsta populācijas vēsture.
        for _ in range(279):
            self.next_generation()
        self.dragging = None
        self.library = False
        self.selected = NAMES.index("119P4H1V0")
        self.offset = 0
        self.query = ""
        self.c.bind("<Configure>", self.resize)
        self.c.bind("<Button-1>", self.click)
        self.c.bind("<Button-3>", self.click)
        self.c.bind("<Double-Button-1>", self.double)
        self.c.bind("<B1-Motion>", self.drag)
        self.c.bind("<B3-Motion>", self.drag)
        self.c.bind("<ButtonRelease>", self.release)
        self.c.bind("<MouseWheel>", self.wheel)
        root.bind("<KeyPress>", self.key)

    def xy(self, x, y):
        return round(self.ox+x*self.s), round(self.oy+y*self.s)

    def mouse(self, e):
        return (e.x-self.ox)/self.s, (e.y-self.oy)/self.s

    def rect(self, x, y, w, h, color, tag="ui", border=""):
        return self.c.create_rectangle(*self.xy(x,y), *self.xy(x+w,y+h), fill=color,
                                       outline=border, tags=tag)

    def text(self, x, y, value, size=13, color=TEXT, bold=False, anchor="w", tag="ui"):
        return self.c.create_text(*self.xy(x,y), text=value, anchor=anchor, fill=color,
                                  font=("Segoe UI", -max(8, round(size*self.s)),
                                        "bold" if bold else "normal"), tags=tag)

    def resize(self, e):
        self.s = min(e.width/1236, e.height/765)
        self.ox = (e.width-1236*self.s)/2
        self.oy = (e.height-765*self.s)/2
        self.layout()

    def layout(self):
        self.c.delete("all")
        self.items.clear()
        self.rect(0,0,1236,115,PANEL)
        self.rect(25,58,4,32,MINT)
        self.text(44,74,"LIFE / LAB",34,TEXT,True)
        self.text(242,74,"MAZA PASAULE. BEZGALĪGI RAKSTI.",13,DIM)
        self.text(25,119,"01 / DZĪVAIS LAUKUMS",13,DIM)
        self.text(893,119,"64 × 40  /  B3:S23",13,DIM,anchor="e")
        self.rect(X,Y,896,560,BOARD,border=BORDER)
        if self.grid:
            for i in range(1, WIDTH):
                self.c.create_line(*self.xy(X+i*CELL,Y),*self.xy(X+i*CELL,Y+560),fill=GRID)
            for i in range(1, HEIGHT):
                self.c.create_line(*self.xy(X,Y+i*CELL),*self.xy(X+896,Y+i*CELL),fill=GRID)
        self.rect(937,135,284,561,PANEL)
        self.text(949,154,"02 / VADĪBAS CENTRS",13,DIM)
        self.text(949,182,"PAAUDZE",12,DIM)
        self.text(1087,182,"DZĪVĀS ŠŪNAS",12,DIM)
        self.rect(949,279,260,36,BUTTON)
        self.text(960,298,"Nākamā paaudze")
        self.text(1192,298,"N",10,DIM,anchor="e")
        self.text(949,357,"SĀKUMA RAKSTI  /  1 · 2 · 3",12,DIM)
        for x, name, key in [(949,"Nejaušs","R"),(1085,"Notīrīt","C")]:
            self.rect(x,374,124,36,BUTTON)
            self.text(x+11,393,name)
            self.text(x+110,393,key,10,DIM,anchor="e")
        self.rect(949,430,260,34,BUTTON)
        self.text(960,448,"Life Lexicon  /  izvēlēties")
        self.text(1184,448,"▼",11,DIM)
        self.text(949,493,"SIMULĀCIJAS TEMPS",12,DIM)
        for i, (name, value) in enumerate([("Rediģēt darbībā",self.edit), ("Režģis",self.grid),
                                            ("Savienotas malas",self.world.wrap), ("Šūnu pēdas",self.trails)]):
            y = 544+i*38
            self.rect(949,y,260,31,BUTTON)
            self.text(960,y+16,name)
            self.text(1194,y+15,"●",14,MINT if value else DIM,anchor="center")
        self.text(25,717,"POPULĀCIJA",10,DIM)
        self.rect(25,739,1185,1,BORDER)
        self.text(25,752,"KREISĀ PELE  zīmēt     /     LABĀ PELE  dzēst     /     SPACE  starts · pauze",11,DIM)
        self.text(1209,752,"CONWAY’S GAME OF LIFE  /  ARCADE",10,DIM,anchor="e")
        self.controls()
        self.render()
        if self.library:
            self.dialog()

    def controls(self):
        self.c.delete("controls")
        tag = "controls"
        self.text(1076,74,"●   " + ("SIMULĀCIJA" if self.running else "GAIDA STARTU"),12,MINT,tag=tag)
        self.rect(949,222,260,46,MINT,tag)
        self.text(960,246,"APTURĒT" if self.running else "SĀKT SIMULĀCIJU",14,BG,True,tag=tag)
        self.text(1182,246,"SPACE",10,BG,anchor="e",tag=tag)
        self.text(1196,495,f"{self.speed} / sek",13,TEXT,True,"e",tag)
        x = 961+236*(self.speed-1)/59
        self.rect(961,524,236,4,BORDER,tag)
        self.rect(961,524,x-961,4,MINT,tag)
        self.c.create_oval(*self.xy(x-5,521),*self.xy(x+5,531),outline=MINT,
                           width=max(2,round(3*self.s)),fill=BG,tags=tag)

    def render(self):
        live = self.world.cells
        colors = {p: MINT if age <= 2 else BLUE for p, age in live.items()}
        if self.trails:
            fade = ["#10202c", "#122f3a", "#16404a", "#1a5056"]
            colors.update({p: fade[t-1] for p,t in self.ghosts.items() if p not in live})
        for p in self.items.keys()-colors.keys():
            self.c.delete(self.items.pop(p)[0])
        for (x,y), color in colors.items():
            pos = x,y
            if pos not in self.items:
                item = self.rect(X+x*CELL+1.5,Y+y*CELL+1.5,11,11,color,"cell")
                self.items[pos] = item,color
            elif self.items[pos][1] != color:
                item = self.items[pos][0]
                self.c.itemconfigure(item,fill=color)
                self.items[pos] = item,color
        self.c.delete("stats")
        self.text(949,206,f"{self.world.generation:05d}",29,TEXT,True,tag="stats")
        self.text(1087,206,str(len(live)),29,MINT,True,tag="stats")
        self.text(774,717,f"BLĪVUMS  {len(live)/(WIDTH*HEIGHT):.1%}",12,DIM,tag="stats")
        if self.world.period and live:
            self.text(695,717,f"P{self.world.period}",11,MINT,tag="stats")
        if len(self.pop)>1:
            low, high = min(self.pop), max(self.pop)
            points = [self.xy(137+3*i, 728-22*(val-low)/max(60,high-low))
                      for i,val in enumerate(self.pop)]
            self.c.create_line(points, fill=MINT, tags="stats")

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
        self.timer = None
        self.running = False
        self.controls()

    def toggle(self):
        if self.running:
            self.pause()
        elif self.world.cells:
            self.running = True
            self.controls()
            self.tick()

    def next_generation(self):
        before = self.world.cells
        self.world.step()
        if self.trails:
            self.ghosts = {p:t-1 for p,t in self.ghosts.items() if t>1 and p not in self.world.cells}
            self.ghosts.update({p:4 for p in before.keys()-self.world.cells.keys()})
        self.pop.append(len(self.world.cells))

    def advance(self):
        self.next_generation()
        self.render()

    def tick(self):
        self.timer = None
        self.advance()
        if self.world.cells:
            self.timer = self.root.after(round(1000/self.speed), self.tick)
        else:
            self.ghosts.clear()
            self.pause()
            self.render()

    def step(self):
        self.pause()
        self.advance()

    def reset(self, cells):
        self.replace(World(cells, self.world.wrap))

    def replace(self, world):
        self.pause()
        self.world = world
        self.library = False
        self.ghosts.clear()
        self.pop = deque([len(world.cells)],maxlen=180)
        self.layout()

    def open_library(self):
        self.pause()
        self.library = True
        self.query = ""
        self.dialog()

    def dialog(self):
        c = self.c
        c.delete("modal")
        def box(x,y,w,h,color,border=""):
            return self.rect(x,y,w,h,color,"modal",border)
        def txt(x,y,text,size=13,color=TEXT,bold=False,anchor="w"):
            return self.text(x,y,text,size,color,bold,anchor,"modal")
        c.create_rectangle(*self.xy(0,115),*self.xy(1236,765),fill="#000000",
                           stipple="gray50",outline="",tags="modal")
        box(652,199,560,430,PANEL,BORDER)
        txt(668,218,"LIFE LEXICON / RAKSTU BIBLIOTĒKA",14,MINT,True)
        txt(1196,218,self.query[-16:] or f"{self.selected+1} / {len(NAMES)}",11,DIM,anchor="e")
        for i,name in enumerate(NAMES[self.offset:self.offset+16]):
            y = 252 + 21*i
            active = i+self.offset == self.selected
            if active:
                box(664,y-10,260,20,"#213545")
                box(664,y-10,2,20,MINT)
            label = title(name)
            txt(676,y,label if len(label)<=29 else label[:28]+"…",13,MINT if active else TEXT)
            txt(907,y,str(COUNTS[name]),12,DIM,anchor="e")
        name = NAMES[self.selected]
        rows = DATA[name]
        w, h = max(map(len,rows)), len(rows)
        box(944,243,256,236,BG)
        size = min(24,222//w,210//h)
        for j,row in enumerate(rows):
            for i,ch in enumerate(row):
                if ch=="O":
                    box(1072+(i-w/2)*size,361+(j-h/2)*size,size-1,size-1,MINT)
        txt(952,497,title(name),18 if len(name)<23 else 12,TEXT,True)
        txt(952,520,f"{w} × {h}  /  {COUNTS[name]} šūnas",12,DIM)
        txt(952,544,"Aizstās laukumu un apturēs simulāciju.",12,DIM)
        txt(668,606,"Stephen A. Silver · Life Lexicon · CC BY-SA 3.0",11,DIM)
        box(952,573,248,36,MINT)
        txt(965,591,"IELĀDĒT RAKSTU   /   ENTER",14,BG,True)

    def choose(self, index):
        self.selected = min(len(NAMES)-1, max(0,index))
        self.offset = max(self.selected-15, min(self.offset,self.selected))
        self.dialog()

    def accept(self):
        self.reset(cells_for(NAMES[self.selected]))

    def wheel(self, e):
        if self.library:
            self.query = ""
            self.choose(self.selected + (-3 if e.delta>0 else 3))

    def double(self, e):
        x,y = self.mouse(e)
        if self.library and 664<=x<924 and 242<=y<578:
            self.accept()
        else:
            self.click(e)

    def click(self, e):
        x,y = self.mouse(e)
        if self.library:
            if 664<=x<924 and 242<=y<578:
                self.query = ""
                self.choose(self.offset + int((y-242)//21))
            elif 952<=x<=1200 and 573<=y<=609:
                self.accept()
            elif not (652<=x<=1212 and 199<=y<=629):
                self.library = False
                self.c.delete("modal")
            return
        if X<=x<X+896 and Y<=y<Y+560:
            if self.running and not self.edit:
                return
            self.dragging = "erase" if e.num==3 else "draw"
            self.last = None
            self.drag(e)
            return
        if not 949<=x<=1209 or e.num!=1:
            return
        if 222<=y<=268:
            self.toggle()
        elif 279<=y<=315:
            self.step()
        elif 374<=y<=410:
            self.reset(random_board() if x<1080 else {})
        elif 430<=y<=464:
            self.open_library()
        elif 510<=y<=540:
            self.dragging = "speed"
            self.drag(e)
        elif 544<=y<689 and (y-544)%38<31:
            option = int((y-544)//38)
            if option==0:
                self.edit = not self.edit
            elif option==1:
                self.grid = not self.grid
            elif option==2:
                self.world.wrap = not self.world.wrap
                self.world.reset_history()
            else:
                self.trails = not self.trails
                self.ghosts.clear()
            self.layout()

    def release(self, e):
        self.dragging = None

    def drag(self, e):
        if not self.dragging or self.library:
            return
        x,y = self.mouse(e)
        if self.dragging=="speed":
            self.speed = max(1,min(60,1+round((x-961)*59/236)))
            self.controls()
            return
        x,y = int((x-X)//CELL), int((y-Y)//CELL)
        if not inside(x,y) or (self.running and not self.edit):
            return
        a,b = self.last or (x,y)
        n = max(1,abs(x-a),abs(y-b))
        for i in range(1,n+1):
            p = round(a+(x-a)*i/n), round(b+(y-b)*i/n)
            if self.dragging=="erase":
                self.world.cells.pop(p,None)
            else:
                self.world.cells[p] = 1
            self.ghosts.pop(p,None)
        self.last = x,y
        self.world.reset_history()
        self.pop[-1] = len(self.world.cells)
        self.render()

    def file(self, save):
        self.pause()
        chooser = filedialog.asksaveasfilename if save else filedialog.askopenfilename
        path = chooser(initialdir=HERE,defaultextension=".json",filetypes=[("Laukums","*.json")])
        if path:
            try:
                if save:
                    if Path(path).resolve()==(HERE/"lexicon.json").resolve():
                        raise ValueError("Izvēlies citu faila nosaukumu.")
                    self.world.save(Path(path))
                else:
                    self.replace(World.load(Path(path)))
            except (OSError,ValueError) as err:
                messagebox.showerror("Faila kļūda",str(err))

    def key(self,e):
        k = e.keysym.lower()
        if self.library:
            moves = {"up":-1,"down":1,"prior":-16,"next":16,"home":-len(NAMES),"end":len(NAMES)}
            if k=="escape":
                self.library = False
                self.c.delete("modal")
            elif k in ("return","kp_enter"):
                self.accept()
            elif k in moves:
                self.query = ""
                self.choose(self.selected+moves[k])
            elif k=="backspace" or (e.char and e.char.isprintable()):
                query = self.query[:-1] if k=="backspace" else self.query+e.char.lower()
                idx = next((i for i,n in enumerate(NAMES) if n.lower().startswith(query)),None)
                if idx is not None:
                    self.query = query
                    self.choose(idx)
            return
        if k=="space":
            self.toggle()
        elif k in ("n","right"):
            self.step()
        elif k=="r":
            self.reset(random_board())
        elif k=="c":
            self.reset({})
        elif k=="l":
            self.open_library()
        elif k in ("1","2","3"):
            self.reset(cells_for(["101","pulsar","Gosper glider gun"][int(k)-1]))
        elif e.state & 4 and k in ("s","o"):
            self.file(k=="s")


if __name__=="__main__":
    window = tk.Tk()
    Lab(window)
    window.mainloop()
