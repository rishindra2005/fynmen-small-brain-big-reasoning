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
        p=[.95,.92,.97,.9,.43,.94,.9]; w=["so","Ravi","is","the","brother","of","Asha"]
        bars=VGroup(*[Rectangle(width=.9,height=3*v,stroke_width=0,fill_color=RD if v<.5 else BL,fill_opacity=.9) for v in p]).arrange(RIGHT,buff=.6,aligned_edge=DOWN).shift(UP*.3)
        lab=VGroup(*[T(s,24).next_to(b,DOWN,buff=.2) for s,b in zip(w,bars)]); pc=T("43%",30,RD,BOLD).next_to(bars[4],UP,buff=.15); al=T("“brother” or “sister”?",34,YE,BOLD).to_edge(DOWN,buff=.6); note=T("illustration: how sure the model was of each word",22,GY).to_edge(UP,buff=.5)
        self.beat("c5",(.08,AnimationGroup(FadeIn(note),LaggedStart(*[AnimationGroup(GrowFromEdge(b,DOWN),FadeIn(t)) for b,t in zip(bars,lab)],lag_ratio=.12)),1.8),(.62,FadeIn(pc),.4),(.75,FadeIn(al),.5),(.9,Indicate(bars[4],color=RD),.8),pad=.5); self.clear_all()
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
        a=vote(["Tue"]*3,"Tue").move_to(UP*2.6+LEFT*2.3); at=T("agree: stop",28,GR,BOLD).next_to(a,RIGHT,buff=.6)
        b=vote(["Grace","Varun","Grace","Grace","Omkar"],"Grace").move_to(UP*1.2+LEFT*1.4); bt=T("majority: Grace",28,GR,BOLD).next_to(b,RIGHT,buff=.4)
        s=T("0.74  →  0.79",54,GR,BOLD).shift(DOWN*.35)
        cmd=VGroup(M("$ python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/",17,TL),M("$ python validate.py predictions.csv test_inputs.jsonl generations.jsonl",17,TL),M("rows=1240 expected=1240",17,GY),M("VALID",22,GR)).arrange(DOWN,buff=.17,aligned_edge=LEFT).shift(DOWN*2.4)
        self.beat("g1",(.08,LaggedStart(*[FadeIn(x) for x in a],lag_ratio=.3),.9),(.2,FadeIn(at),.3),(.33,FadeIn(b[:3]),.4),(.42,LaggedStart(*[FadeIn(x) for x in b[3:]],lag_ratio=.5),.6),(.5,FadeIn(bt),.3),(.62,FadeIn(s),.5),(.82,AnimationGroup(FadeIn(card(cmd,GY,.25)),LaggedStart(*[FadeIn(c) for c in cmd],lag_ratio=.4)),1.5),pad=.8); self.clear_all()
        h=T("Brand-new puzzle types",38,WHITE,BOLD).to_edge(UP,buff=.6); X=VGroup(*[VGroup(Rectangle(width=8*v,height=.8,stroke_width=0,fill_color=c,fill_opacity=.9),T(l,28,c,BOLD)).arrange(RIGHT,buff=.3) for v,l,c in ((.591,"0.59  original",GY),(.595,"0.60  ours (earlier version)",BL))]).arrange(DOWN,buff=.5,aligned_edge=LEFT)
        z=T("still the hard part",36,YE,BOLD).shift(DOWN*2.4)
        self.beat("h1",(.1,FadeIn(h),.4),(.3,LaggedStart(*[GrowFromEdge(x,LEFT) for x in X],lag_ratio=.4),1.2),(.8,FadeIn(z),.5)); self.clear_all()
        e1=T("A small brain doesn't need to think longer.",42,GY); e2=T("It needs to write down the right steps.",46,YE,BOLD); VGroup(e1,e2).arrange(DOWN,buff=.5).shift(UP*.4); c=VGroup(T("Risheendra MN",34,WHITE,BOLD),T("Team fynmen  ·  Small Brain, Big Reasoning",26,GY)).arrange(DOWN,buff=.2).to_edge(DOWN,buff=.7)
        self.beat("h2",(.22,FadeIn(e1),.6),(.6,Write(e2),1),(.88,FadeIn(c),.4),pad=1.5)
