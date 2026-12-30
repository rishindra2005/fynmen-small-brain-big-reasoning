import json
from manim import *
L=json.load(open("audio/len.json")); BG="#0f1420"; config.background_color=BG
BL,YE,GR,RD,GY,TL="#58C4DD","#FFD75F","#83C167","#FC6255","#8b93a7","#5CD0B3"
def T(s,z=34,c=WHITE,w=NORMAL,**k): return Text(s,font="Inter",font_size=z,color=c,weight=w,**k)
def M(s,z=34,c=WHITE,**k): return Text(s,font="DejaVu Sans Mono",font_size=z,color=c,**k)
def card(m,c=GY,b=.3): return RoundedRectangle(width=m.width+2*b,height=m.height+2*b,corner_radius=.15,stroke_color=c,stroke_width=2,fill_color="#182033",fill_opacity=1).move_to(m)
class S(Scene):
    def beat(self,n,*steps,pad=.35):
        """steps: (fraction of the narration at which to start, animation, run_time)"""
        d=L[n]; self.add_sound(f"audio/{n}.wav"); t=0
        for at,an,rt in steps:
            if at*d-t>.04: self.wait(at*d-t); t=at*d
            self.play(an,run_time=rt); t+=rt
        if d+pad-t>.04: self.wait(d+pad-t)
    def clear_all(self): self.play(*[FadeOut(m) for m in self.mobjects],run_time=.35)
class A(S):
    def construct(self):
        def row(w,c=WHITE): return VGroup(*[VGroup(Square(.95,stroke_color=c,stroke_width=2,fill_color="#182033",fill_opacity=1),M(x,42,c)) for x in w]).arrange(RIGHT,buff=.25)
        a,b=row("CLOUD",BL),row("GJSSH",YE); VGroup(a,b).arrange(DOWN,buff=1.1).shift(UP*1.4)
        q,r=row("SILVER",BL),row("??????",YE); VGroup(q,r).arrange(DOWN,buff=.7).shift(DOWN*2.1)
        self.beat("a1",(0,LaggedStart(*[FadeIn(x,shift=UP*.2) for x in a],lag_ratio=.12),.9),(.42,LaggedStart(*[TransformFromCopy(x,y) for x,y in zip(a,b)],lag_ratio=.12),1.1),(.75,LaggedStart(*[FadeIn(x) for x in [*q,*r]],lag_ratio=.05),.7))
        sh=["+4","−2","+4","−2","+4"]; ar=VGroup(*[Arrow(x.get_bottom(),y.get_top(),buff=.08,stroke_width=4,color=GR if s[0]=="+" else RD) for x,y,s in zip(a,b,sh)])
        lb=VGroup(*[T(s,26,m.get_color(),BOLD).next_to(m,RIGHT,buff=.06) for s,m in zip(sh,ar)]); st=[.2,.38,.54,.62,.7]
        ans=row("WGPTIP",GR).move_to(r)
        self.beat("a2",*[(f,AnimationGroup(GrowArrow(m),FadeIn(l)),.4) for f,m,l in zip(st,ar,lb)],(.84,LaggedStart(*[ReplacementTransform(x,y) for x,y in zip(r,ans)],lag_ratio=.08),.8))
        self.clear_all()
        import random; random.seed(3)
        cols=VGroup(*[VGroup(*[Circle(.13,color=BL,fill_opacity=random.uniform(.15,1),stroke_width=1.5) for _ in range(n)]).arrange(DOWN,buff=.22) for n in (5,8,8,5)]).arrange(RIGHT,buff=1.1).shift(UP*.5)
        ed=VGroup(*[Line(p.get_center(),q.get_center(),stroke_width=1,stroke_opacity=.25,color=BL) for x,y in zip(cols,cols[1:]) for p in x for q in y])
        no=VGroup(*[VGroup(T(w,28,GY),Cross(stroke_color=RD,stroke_width=4).scale(.25)).arrange(RIGHT,buff=.2) for w in ("calculator","code","search")]).arrange(RIGHT,buff=.9).to_edge(DOWN,buff=.9)
        ti=VGroup(T("Can a small brain reason?",50,YE,BOLD),T("by Risheendra MN  ·  Team fynmen",26,GY)).arrange(DOWN,buff=.25).to_edge(DOWN,buff=.6)
        self.beat("a3",(0,AnimationGroup(FadeIn(ed),FadeIn(cols)),.8),(.3,LaggedStart(*[FadeIn(n) for n in no],lag_ratio=.5),1.5),(.82,FadeOut(no),.25),(.86,Write(ti),.8),pad=1.4); self.clear_all()
class B(S):
    def construct(self):
        t=VGroup(T("Qwen3.5-2B",46,BL,BOLD),T("1,881,825,088 parameters",28,GY)).arrange(DOWN,buff=.18).to_edge(UP,buff=.5)
        d=VGroup(*[Dot(radius=.11,color=GR) for _ in range(205)]).arrange_in_grid(cols=25,buff=.2).shift(DOWN*.3)
        cap=T("120 wrong",34,RD,BOLD).to_edge(DOWN,buff=.7)
        self.beat("b1",(0,FadeIn(t),.6),(.4,FadeIn(d,lag_ratio=.01),.9),(.65,AnimationGroup(LaggedStart(*[x.animate.set_color(RD) for x in d[85:]],lag_ratio=.006),FadeIn(cap)),1.2))
        cp=VGroup(T("82 ran out of room",34,YE,BOLD),T("38 other errors",34,RD,BOLD)).arrange(RIGHT,buff=1).move_to(cap); fix=T("Fix: teach it to be brief?",42,WHITE,BOLD).move_to(cap)
        self.beat("b2",(.2,AnimationGroup(LaggedStart(*[x.animate.set_color(YE) for x in d[85:167]],lag_ratio=.008),ReplacementTransform(cap,cp)),1.3),(.8,ReplacementTransform(cp,fix),.6),pad=.5); self.clear_all()
class C(S):
    def construct(self):
        g=M("G → Q  (+14)",64); x=T("actually +10",38,RD,BOLD).next_to(g,DOWN,buff=.5)
        self.beat("c1",(.3,Write(g),1),(.62,AnimationGroup(FadeIn(x,shift=UP*.2),g[-5:].animate.set_color(RD)),.6))
        self.play(FadeOut(x),g.animate.scale(.7).to_edge(UP,buff=.7),run_time=.4)
        jobs=VGroup(*[(lambda m:VGroup(card(m,BL),m))(T(s,32)) for s in ("find G","find Q","subtract")]).arrange(RIGHT,buff=.6).shift(UP*.7)
        tok=(lambda m:VGroup(card(m,YE),m))(M("1 token",36,YE)).shift(DOWN*1.6)
        self.beat("c2",(.15,LaggedStart(*[FadeIn(j,shift=DOWN*.2) for j in jobs],lag_ratio=.6),1.7),(.5,FadeIn(tok),.4),(.72,LaggedStart(*[j.animate.scale(.2).move_to(tok).set_opacity(0) for j in jobs],lag_ratio=.15),.9),(.86,Wiggle(tok),.7))
        ex=VGroup(M("G  =  7",50,BL),M("Q  =  17",50,BL),M("17 − 7  =  10",50,GR)).arrange(DOWN,buff=.45); 
        self.play(*[FadeOut(m) for m in [*jobs,tok]],run_time=.25)
        self.beat("c3",(.22,FadeIn(ex[0]),.3),(.38,FadeIn(ex[1]),.3),(.55,FadeIn(ex[2]),.4))
        self.clear_all()
        l=VGroup(T("COMPRESS",42,BL,BOLD),T("whatever repeats the puzzle",26,GY),T("“By clue 7, Kabir's exam is on Thursday”",22),M("c7: Kabir = Thu",30,BL)).arrange(DOWN,buff=.4)
        r=VGroup(T("SPELL OUT",42,GR,BOLD),T("whatever computes",26,GY),M("G->Q",24),M("G7->Q17: 17-7=10",30,GR)).arrange(DOWN,buff=.4); VGroup(l,r).arrange(RIGHT,buff=1)
        self.beat("c4",(.35,FadeIn(l,shift=RIGHT*.2),.6),(.7,FadeIn(r,shift=LEFT*.2),.6),pad=.9); self.clear_all()
class D(S):
    def bar(self,v,c,l,h=4):
        r=Rectangle(width=1.3,height=h*v,stroke_width=0,fill_color=c,fill_opacity=.9); return VGroup(r,T(f"{v:.2f}",34,c,BOLD).next_to(r,UP,buff=.12),T(l,24,GY).next_to(r,DOWN,buff=.18))
    def construct(self):
        a,b=self.bar(.66,BL,"before training"),self.bar(.54,RD,"after 36 steps"); VGroup(a,b).arrange(RIGHT,buff=1.6,aligned_edge=DOWN).shift(DOWN*.3); h=T("Unfamiliar puzzle types",36,WHITE,BOLD).to_edge(UP,buff=.5)
        self.beat("d0",(.35,AnimationGroup(FadeIn(h),FadeIn(a)),.7),(.68,FadeIn(b,shift=UP*.2),.7)); self.clear_all()
        src=VGroup(*[(lambda m,c:VGroup(card(m,c,.25),m))(T(s,27),c) for s,c in (("competition puzzles",BL),("our own harder ones",GR),("open datasets",TL),("solved by the model itself ✓",YE))]).arrange(DOWN,buff=.4,aligned_edge=LEFT).to_edge(LEFT,buff=.9)
        n=VGroup(T("26,921",60,WHITE,BOLD),T("worked examples",28,GY)).arrange(DOWN,buff=.15).shift(RIGHT*3.4); ar=VGroup(*[Line(s.get_right(),n.get_left()+LEFT*.3,color=s[0].get_stroke_color(),stroke_width=3,stroke_opacity=.7) for s in src])
        self.beat("d1",(.12,FadeIn(n),.5),*[(f,AnimationGroup(FadeIn(s,shift=RIGHT*.2),Create(l)),.5) for f,s,l in zip((.3,.42,.55,.66),src,ar)],(.88,Indicate(src[3],color=YE),.7)); self.clear_all()
        big=Rectangle(width=9,height=.9,stroke_width=0,fill_color=GY,fill_opacity=.45); sm=Rectangle(width=9*.0179,height=.9,stroke_width=0,fill_color=YE,fill_opacity=1).align_to(big,LEFT); g=VGroup(big,sm).shift(UP*2.4)
        t=T("trained adapters: 1.8% of the model's size   ·   3.4 hours   ·   2 free GPUs",25,YE).next_to(g,DOWN,buff=.25)
        x,y=self.bar(.39,GY,"original",3.2),self.bar(.74,GR,"ours, one answer",3.2); VGroup(x,y).arrange(RIGHT,buff=1.8,aligned_edge=DOWN).shift(DOWN*1.75)
        self.beat("d2",(.03,FadeIn(big),.4),(.1,GrowFromEdge(sm,LEFT),.5),(.2,FadeIn(t),.5),(.72,FadeIn(x),.5),(.86,FadeIn(y,shift=UP*.3),.6),pad=.7); self.clear_all()
class E(S):
    def construct(self):
        import random; random.seed(5)
        o=LEFT*3.6+DOWN*.2; circ=Circle(2.2,color=GY,stroke_width=2).move_to(o); an=[random.uniform(0,TAU) for _ in range(12)]; cs=[BL,YE,GR,RD,TL,"#C792EA"]*2
        ar=VGroup(*[Arrow(o,o+2.15*np.array([np.cos(q),np.sin(q),0]),buff=0,color=c,stroke_width=5,max_tip_length_to_length_ratio=.12) for q,c in zip(an,cs)]); cap=T("each arrow: one puzzle's “thought”",24,GY).next_to(circ,DOWN,buff=.3); h=T("JEPA: question should point to its solution",34,WHITE,BOLD).to_edge(UP,buff=.45)
        ax=Axes(x_range=[0,10,5],y_range=[0,1,.5],x_length=4.6,y_length=2.9,axis_config=dict(color=GY,include_ticks=False,tip_length=.15)).shift(RIGHT*3.4+UP*.2); cv=ax.plot(lambda x:.9*np.exp(-.9*x)+.03,color=GR,stroke_width=5); lt=T("training loss (sketch)",24,GR).next_to(ax,DOWN,buff=.2); sc=T("score change: none we could measure",27,RD,BOLD).next_to(lt,DOWN,buff=.3)
        self.beat("e1",(0,AnimationGroup(FadeIn(h),Create(circ),FadeIn(cap)),.7),(.15,LaggedStart(*[GrowArrow(a) for a in ar],lag_ratio=.08),1.4),(.55,AnimationGroup(Create(ax),Create(cv),FadeIn(lt)),1.2),(.84,FadeIn(sc),.4))
        new=VGroup(*[Arrow(o,o+2.15*np.array([np.cos(q),np.sin(q),0]),buff=0,color=c,stroke_width=5,max_tip_length_to_length_ratio=.12) for q,c in zip([.75+.022*(i-6) for i in range(12)],cs)])
        nn=VGroup(T("different puzzles look alike",26,GY),T("16%  →  95%",56,RD,BOLD)).arrange(DOWN,buff=.25).shift(RIGHT*3.4)
        self.beat("e2",(.28,Transform(ar,new),1.8),(.62,FadeOut(VGroup(ax,cv,lt,sc)),.3),(.66,FadeIn(nn),.5),pad=.6); self.clear_all()
        def r(l,a,b,c): 
            t=T(l,28); bg=Rectangle(width=6,height=.5,stroke_width=0,fill_color="#232c42",fill_opacity=1); f=Rectangle(width=6*a/30,height=.5,stroke_width=0,fill_color=GY,fill_opacity=.9); q=T(f"{a}/30",28,GY,BOLD); t.move_to(LEFT*4.6); bg.next_to(LEFT*2.6,RIGHT,buff=0); f.align_to(bg,LEFT); q.next_to(bg,RIGHT,buff=.3)
            g=VGroup(t,bg,f,q); f2=Rectangle(width=6*b/30,height=.5,stroke_width=0,fill_color=c,fill_opacity=.95).align_to(bg,LEFT); q2=T(f"{b}/30",28,c,BOLD).next_to(bg,RIGHT,buff=.3); return g,f2,q2
        R=[r("harder codes",10,23,GR),r("seating",24,18,RD),r("number series",25,20,RD)]
        for k,(g,f,q) in enumerate(R):
            for m in (g,f,q): m.shift(UP*(1.8-1.1*k))
        up=lambda x: AnimationGroup(Transform(x[0][2],x[1]),Transform(x[0][3],x[2]))
        h2=T("The last evening: drill the weakest skill",34,WHITE,BOLD).to_edge(UP,buff=.45)
        self.beat("f1",(0,AnimationGroup(FadeIn(h2),*[FadeIn(x[0]) for x in R]),.7),(.6,up(R[0]),1.2))
        v=T("overall  0.79 → 0.77      loss  −43%",34,YE,BOLD).shift(DOWN*1.9); m=T("Trust the answers, not the loss.",40,WHITE,BOLD).shift(DOWN*2.9)
        self.beat("f2",(.03,up(R[1]),.8),(.17,up(R[2]),.8),(.34,FadeIn(v),.5),(.8,Write(m),.9),pad=.6); self.clear_all()
class G(S):
    def construct(self):
        def vote(xs,win): return VGroup(*[(lambda m:VGroup(card(m,GR if x==win else RD,.2),m))(M(x,30)) for x in xs]).arrange(RIGHT,buff=.35)
        def hb(v,c,l): r=Rectangle(width=8*v,height=.85,stroke_width=0,fill_color=c,fill_opacity=.9); return VGroup(r,T(f"{v*100:.0f}%",36,c,BOLD),T(l,26,GY)).arrange(RIGHT,buff=.3)
        h=T("Reasoning, or remembering?",42,WHITE,BOLD).to_edge(UP,buff=.6); sub=T("10 puzzle types it had never seen",28,GY).next_to(h,DOWN,buff=.25)
        X=VGroup(hb(.70,GY,"original"),hb(.46,RD,"ours")).arrange(DOWN,buff=.5,aligned_edge=LEFT).shift(DOWN*.4); z=T("training made it narrower",36,YE,BOLD).shift(DOWN*2.7)
        self.beat("h1",(.05,FadeIn(h),.5),(.42,FadeIn(sub),.4),(.62,FadeIn(X[0],shift=RIGHT*.2),.5),(.76,FadeIn(X[1],shift=RIGHT*.2),.5),(.87,FadeIn(z),.5),pad=.5); self.clear_all()
        h=T("A second round, for breadth",42,WHITE,BOLD).to_edge(UP,buff=.8); X=VGroup(T("127 kinds of puzzle",42,YE,BOLD),T("new puzzles   44%  →  52%",42,GR,BOLD)).arrange(DOWN,buff=.7); z=T("better, but not enough",36,GY,BOLD).shift(DOWN*2.4); n=T("three votes, original model not used",22,GY).to_edge(DOWN,buff=.5)
        self.beat("h4",(.02,FadeIn(h),.5),(.14,AnimationGroup(FadeIn(X[0]),FadeIn(n)),.5),(.62,FadeIn(X[1]),.5),(.88,FadeIn(z),.4),pad=.4); self.clear_all()
        a=vote(["Tue"]*3,"Tue").move_to(UP*1.8+LEFT*2.4); at=T("agree: right 9 times in 10",30,GR,BOLD).next_to(a,RIGHT,buff=.6); b=vote(["Grace","Varun","Omkar"],"").move_to(DOWN*.4+LEFT*2.4); bt=T("disagree: somewhere new?",30,RD,BOLD).next_to(b,RIGHT,buff=.6); VGroup(a,at,b,bt).move_to(ORIGIN)
        self.beat("g1",(.15,LaggedStart(*[FadeIn(x) for x in a],lag_ratio=.4),1.1),(.45,FadeIn(at),.5),(.72,LaggedStart(*[FadeIn(x) for x in b],lag_ratio=.3),.8),(.85,FadeIn(bt),.5),pad=.4); self.clear_all()
        base=(lambda m:VGroup(card(m,BL,.45),m))(T("original model",34,BL,BOLD)).shift(LEFT*3.4+UP*1.6); add=(lambda m:VGroup(card(m,YE,.25),m))(T("+ our add-on",28,YE,BOLD)).next_to(base,DOWN,buff=.12); sz=T("1.88B + 0.03B parameters",22,GY).next_to(add,DOWN,buff=.25)
        q1=T("3 answers agree  →  keep",30,GR,BOLD); q2=T("disagree  →  original compares, all vote",30,BL,BOLD); VGroup(q1,q2).arrange(DOWN,buff=.45,aligned_edge=LEFT).move_to(RIGHT*2.9+UP*1.3)
        r=VGroup(T("new puzzles   46%  →  71%",40,GR,BOLD),T("harder   72%  →  80%",40,GR,BOLD)).arrange(RIGHT,buff=.9).shift(DOWN*1.1)
        cmd=VGroup(M("$ python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/",17,TL),M("$ python validate.py predictions.csv test_inputs.jsonl generations.jsonl",17,TL),M("VALID",20,GR)).arrange(DOWN,buff=.15,aligned_edge=LEFT).shift(DOWN*2.8)
        self.beat("h3",(.02,AnimationGroup(FadeIn(base),FadeIn(add),FadeIn(sz)),.5),(.2,add.animate.set_opacity(.15),.5),(.3,AnimationGroup(add.animate.set_opacity(1),FadeIn(q1)),.5),(.38,FadeIn(q2),.5),(.68,FadeIn(r[0]),.4),(.84,FadeIn(r[1]),.3),(.9,AnimationGroup(FadeIn(card(cmd,GY,.22)),FadeIn(cmd)),.6),pad=1.2); self.clear_all()
        e1=T("A small brain doesn't need to think longer.",42,GY); e2=T("It needs to write down the right steps.",46,YE,BOLD); VGroup(e1,e2).arrange(DOWN,buff=.5).shift(UP*.4); c=VGroup(T("Risheendra MN",34,WHITE,BOLD),T("Team fynmen  ·  Small Brain, Big Reasoning",26,GY)).arrange(DOWN,buff=.2).to_edge(DOWN,buff=.7)
        self.beat("h2",(.22,FadeIn(e1),.6),(.6,Write(e2),1),(.88,FadeIn(c),.4),pad=1.5)
