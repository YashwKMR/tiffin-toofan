from kit import *
GL='#0b1013'; TY='#111113'; CR='#c6cad0'; ch=dict(rough=.14,metal=1.); gl=dict(rough=.04,metal=0.)
def cut(st,wheels,R=.352,cy=.30): # extra stations whose underside follows the wheel arch
    st=[list(q) for q in st]; Z=np.array([q[0] for q in st]); out=list(st)
    for zc in wheels:
        for th in np.r_[0,np.linspace(0,np.pi,11),np.pi]:
            z=zc-R*np.cos(th); i=min(max(np.searchsorted(Z,z)-1,0),len(Z)-2); u=(z-Z[i])/(Z[i+1]-Z[i]); q=[a+(b-a)*u for a,b in zip(st[i][:7],st[i+1][:7])]; q[0]=z; q[1]=cy+R*np.sin(th); out.append(q+[st[i][7]])
        a,b=zc-R,zc+R; out=[q if not(a<q[0]<b and q in st) else [q[0],cy+np.sqrt(max(0,R*R-(q[0]-zc)**2))]+q[2:] for q in out]
    k=sorted(range(len(out)),key=lambda i:(round(out[i][0],5),(-1 if any(abs(out[i][0]-(zc-R))<1e-6 for zc in wheels) else 1)*-out[i][1])); return [out[i] for i in k]
def body(st,c,glass=GL,paint_=dict(rough=.16),nc=9,roofc=None):
    """Loft a car shell. st rows: z, y underside, y belt, y top, half width low, half width belt, half width roof, kind.
    kind: b body only, w side glass, s sloping screen (glass top), p pillar."""
    st=[list(r) for r in st]; P=[]
    for z,yu,yb,yt,wl,wb,wr,k in st:
        h=yb-yu; r=[(0,yu),(wl*.80,yu),(wl*.96,yu+.03),(wl,yu+.10),(wb*1.005,yu+h*.45),(wb*1.0,yu+h*.78),(wb*.985,yb-.035),(wb*.955,yb)]; t=yt-yb; u=lambda a:wb*.945+(wr-wb*.945)*a; r+=[(u(.0),yb+.004),(u(.5),yb+t*.50),(u(.93),yb+t*.90),(u(1.)*.965,yb+t*.965),(u(1.)*.86,yb+t*.992),(u(1.)*.45,yb+t+.012*min(1,t*3)),(0,yb+t+.016*min(1,t*3))]; P.append([(x,y,z) for x,y in r])
    P=np.array(P); n=P.shape[1]; g8,g10=8,10; V=[];parts=[]
    I=[(i,j) for i in range(len(P)-1) for j in range(n-1)]; G=[]; B=[]; R=[]
    for i,j in I:
        k0,k1=st[i][7],st[i+1][7]; side=g8<=j<g10+0; top=j>=g10+1; is_s=(k0 in 's' and k1 in 'sSwp') or (k1 in 's' and k0 in 'wp'); (G if (side and k0=='w') or (top and st[i][7]=='s') else R if (j>=g8 and roofc and max(st[i][3]-st[i][2],st[i+1][3]-st[i+1][2])>.09) else B).append((i,j))
    def mk(L,c,off=0.,**k):
        if not L: return []
        t=[]; [t.extend([[i*n+j,(i+1)*n+j+1,(i+1)*n+j],[i*n+j,i*n+j+1,(i+1)*n+j+1]]) for i,j in L]; v=P.reshape(-1,3); a=np.array(t); ar=np.linalg.norm(np.cross(v[a[:,1]]-v[a[:,0]],v[a[:,2]]-v[a[:,0]]),axis=1); a=a[ar>1e-8]; p=surf(v,a,c,33,**k); return both(p)
    out=mk(B,c,**paint_)+mk(R,roofc or c,**paint_)+[ (lambda q:(q['v'].__isub__(q['n']*.006),q)[1])(q) for q in mk(G,glass,**gl)]
    # end caps
    for e,f in((0,False),(len(P)-1,True)):
        q=P[e]; m=q.copy(); m[:,0]=0; out+=[grid(np.array([q,m]),c,60,flip=not f,**paint_),move(grid(np.array([q,m]),c,60,flip=not f,**paint_),mirror=True)]
    return out,P
def wheel(R=.30,w=.19,hub=CR,spokes=0):
    p=[move(lathe([(R*.62,-w/2),(R*.93,-w/2),(R,-w/2+.03),(R,w/2-.03),(R*.93,w/2),(R*.62,w/2)],TY,28,60,rough=.9),rot=(0,0,np.pi/2)),move(lathe([(0,w/2-.045),(R*.16,w/2-.03),(R*.18,w/2-.045),(R*.45,w/2-.055),(R*.58,w/2-.02),(R*.64,w/2-.004),(R*.66,w/2-.01)][::-1],hub,28,40,rough=.3,metal=.9),rot=(0,0,-np.pi/2)),move(disc(R*.62,'#0c0c0d',20,'x',.02,rough=.9),0,0,0)]
    for i in range(5): a=i*2*np.pi/5; p.append(move(rod((0,0,0),(.006,0,0),.012,'#6b6f75',8,**ch),w/2-.038,R*.30*np.cos(a),R*.30*np.sin(a)))
    return join(p)
def arch(R,z,x,c='#070708',w=.24): return both(move(lathe([(0,-w/2),(R,-w/2),(R,w/2),(0,w/2)],c,26,40,rough=.95),x,R*.86,z,rot=(0,0,np.pi/2)))
def lipring(R,z,x,c,y,r=.014,**k): a=np.linspace(-.15,np.pi+.15,22); return both(tube(np.array([[x,y+R*np.sin(t),z+R*np.cos(t)] for t in a]),r,c,6,**k))
def sedan(c,roof=None,glass=GL,taxi=False):
    #      z     yu   yb   yt   wl   wb   wr  kind
    st=[(-1.93,.34,.60,.601,.60,.62,.50,'b'),(-1.915,.30,.68,.681,.70,.72,.58,'b'),(-1.86,.27,.735,.737,.755,.765,.64,'b'),(-1.70,.25,.765,.772,.78,.785,.67,'b'),(-1.20,.24,.805,.822,.79,.795,.69,'b'),(-.80,.24,.835,.862,.795,.80,.69,'b'),(-.735,.24,.84,.875,.795,.80,.685,'s'),(-.50,.24,.848,1.12,.795,.80,.655,'s'),(-.27,.24,.852,1.335,.795,.80,.625,'p'),(-.205,.24,.853,1.355,.795,.80,.62,'w'),(.20,.24,.858,1.392,.795,.80,.615,'w'),(.33,.24,.86,1.395,.795,.80,.615,'p'),(.375,.24,.86,1.395,.795,.80,.615,'w'),(.80,.24,.865,1.38,.795,.80,.615,'w'),(.93,.24,.866,1.365,.795,.80,.62,'p'),(1.06,.24,.868,1.30,.795,.80,.635,'s'),(1.24,.24,.872,1.10,.795,.80,.66,'s'),(1.40,.245,.875,.905,.795,.80,.69,'b'),(1.70,.26,.868,.885,.785,.79,.69,'b'),(1.86,.29,.845,.858,.76,.775,.665,'b'),(1.92,.33,.79,.795,.71,.735,.62,'b'),(1.935,.38,.68,.682,.60,.63,.5,'b')]
    p,P=body(cut(st,(-1.20,1.18)),c,glass,roofc=roof); f=[]
    for z in(-1.20,1.18): f+=arch(.35,z,.46,w=.30)+lipring(.352,z,.79,c,.30,.011,rough=.18)
    f+=both(join(move(rbox(.012,.022,.13,.005,CR,1,**ch),.803,.70,.02),move(rbox(.012,.022,.13,.005,CR,1,**ch),.803,.70,.62),move(rbox(.012,.012,3.3,.004,CR,1,**ch),.797,.60,0),move(rbox(.09,.075,.05,.015,c,2,rough=.2),.865,.915,-.56),move(disc(.040,'#dfe6ea',16,'z',.004,rough=.03,metal=1.),.868,.915,-.533),rod((.79,.87,-.58),(.84,.90,-.56),.008,CR,6,**ch)))
    for z in(-.225,.355,.955): f+=both(move(rbox(.004,.50,.008,.0015,'#050505',1,rough=.8),.8035,.56,z)) # door gaps
    for y,z0,z1 in((.862,-.22,.95),(.31,-.85,.85)): f+=both(move(rbox(.012,.014 if y>.5 else .05,z1-z0,.004,CR if y>.5 else '#0b0b0c',1,rough=.25,metal=1. if y>.5 else 0),.768 if y>.5 else .795,y,(z0+z1)/2))
    for z,s in((-1.965,-1),(1.965,1)): f+=[move(rbox(1.62,.105,.07,.03,CR,2,**ch),0,.43,z)]+both(move(rbox(.06,.10,.22,.025,CR,2,**ch),.80,.43,z-s*.10))+both(move(rbox(.05,.15,.06,.015,'#1a1a1a',1,rough=.7),.34,.45,z+s*.02))
    f+=[move(rbox(.98,.155,.03,.01,'#0a0a0b',1,rough=.5),0,.625,-1.925)]+[move(rbox(.96,.008,.012,.002,CR,1,**ch),0,.565+i*.024,-1.944) for i in range(6)]
    f+=both(join(move(disc(.092,CR,24,'z',.03,**ch),.575,.635,-1.93),move(disc(.078,'#fff4d8',24,'z',.02,rough=.05,glow=.18),.575,.635,-1.945),move(rbox(.11,.05,.03,.01,'#ff9a1f',1,rough=.2,glow=.1),.66,.505,-1.925)))
    f+=both(join(move(rbox(.135,.155,.03,.012,'#c41410',2,rough=.12,glow=.55),.645,.655,1.925),move(rbox(.135,.05,.031,.01,'#ff8f1c',1,rough=.12,glow=.12),.645,.765,1.922)))
    for z,s in((-1.99,-1),(1.955,1)): f+=[move(rbox(.46,.115,.012,.006,'#f2b90f' if taxi else '#e9e9e4',1,rough=.5),0,.435 if s<0 else .60,z+s*.018)]+[move(rbox(.026,.055,.004,.001,'#111',1,rough=.6),-.18+i*.04,.435 if s<0 else .60,z+s*.026) for i in range(10) if i not in(2,5)]
    f+=[rod((.42,.27,1.80),(.42,.27,2.0),.022,'#55585c',10,rough=.5,metal=.8)]+[tube(np.array([(x,.884,-.76),(x+.20,.93,-.70),(x+.36,1.00,-.625)]),.005,'#0a0a0a',5,rough=.6) for x in(-.45,.08)]
    if taxi: # roof carrier and a worn yellow band
        f+=both(join(rod((.50,1.47,-.12),(.50,1.47,.78),.010,'#8b8f95',7,**ch),rod((.50,1.40,-.05),(.50,1.47,-.05),.009,'#8b8f95',6,**ch),rod((.50,1.40,.72),(.50,1.47,.72),.009,'#8b8f95',6,**ch)))+[rod((-.50,1.47,z),(.50,1.47,z),.008,'#8b8f95',6,**ch) for z in np.linspace(-.12,.78,6)]
    w=wheel(); W=[(s*.695,.30,z) for s in(-1,1) for z in(-1.20,1.18)]; f+=[move(w if s>0 else move(w,rot=(0,np.pi,0)),s,y,z) for s,y,z in W]
    return join(p,f)
def hatch(c): # small modern hatchback
    st=[(-1.80,.33,.55,.551,.56,.58,.46,'b'),(-1.775,.27,.66,.662,.68,.70,.56,'b'),(-1.70,.24,.74,.745,.75,.765,.63,'b'),(-1.45,.22,.815,.83,.785,.79,.67,'b'),(-1.05,.21,.875,.915,.795,.80,.68,'b'),(-.90,.21,.89,.945,.795,.80,.67,'s'),(-.55,.21,.90,1.20,.795,.80,.635,'s'),(-.22,.21,.91,1.41,.795,.80,.60,'p'),(-.15,.21,.912,1.43,.795,.80,.595,'w'),(.25,.21,.93,1.475,.795,.80,.59,'w'),(.36,.21,.935,1.478,.795,.80,.59,'p'),(.41,.21,.94,1.478,.795,.80,.59,'w'),(.88,.215,.97,1.455,.795,.80,.60,'w'),(1.02,.22,.985,1.435,.795,.80,.61,'p'),(1.24,.225,.99,1.39,.79,.80,.62,'s'),(1.50,.24,.985,1.09,.775,.79,.645,'s'),(1.60,.27,.93,.965,.755,.775,.645,'b'),(1.66,.31,.80,.805,.70,.735,.60,'b'),(1.675,.37,.62,.622,.60,.64,.5,'b')]
    p,P=body(cut(st,(-1.12,1.08)),c); f=[]
    for z in(-1.12,1.08): f+=arch(.35,z,.46,w=.30)+lipring(.352,z,.79,c,.30,.013,rough=.18)
    f+=both(join(move(rbox(.02,.028,.14,.009,c,1,rough=.16),.806,.80,.10),move(rbox(.02,.028,.14,.009,c,1,rough=.16),.806,.82,.72),move(ell(.075,.055,.05,c,14,rough=.16),.885,.985,-.55),move(ell(.17,.085,.09,'#eef4f8',18,e=.8,rough=.04,glow=.15),.585,.715,-1.665),move(ell(.07,.15,.05,'#c4120e',16,e=.75,rough=.08,glow=.6),.665,.84,1.60)))
    for z in(-.17,.385,1.0): f+=both(move(rbox(.004,.56,.008,.0015,'#050505',1,rough=.8),.8035,.60,z))
    f+=[move(rbox(.9,.10,.03,.012,'#0a0a0b',1,rough=.4),0,.49,-1.788),move(rbox(.62,.045,.03,.01,'#0a0a0b',1,rough=.4),0,.655,-1.765),move(rbox(1.50,.19,.17,.06,'#17181a',3,rough=.6),0,.36,1.615),move(rbox(1.44,.15,.15,.05,'#17181a',3,rough=.6),0,.33,-1.735)]+[move(rbox(.46,.11,.012,.004,'#e9e9e4',1,rough=.5),0,.64 if z>0 else .38,z) for z in(-1.80,1.685)]+[move(rbox(.026,.055,.004,.001,'#111',1,rough=.6),-.18+i*.04,.64,1.693) for i in range(10) if i not in(2,5)]
    w=wheel(hub='#9ea3aa'); f+=[move(w if s>0 else move(w,rot=(0,np.pi,0)),s,.30,z) for s in(-.70,.70) for z in(-1.12,1.08)]; return join(p,f)

def wall(us,vs,cell):
    """A panelled face in local axes: x=us, y=vs, z outward. cell(i,j) -> None | dict(c, z=0, inset=depth, frame=colour, fw=width, glass props...)"""
    P=[]
    for i in range(len(us)-1):
        for j in range(len(vs)-1):
            q=cell(i,j)
            if q is None: continue
            x0,x1,y0,y1=us[i],us[i+1],vs[j],vs[j+1]; z=q.get('z',0.); k={a:q[a] for a in('rough','metal','glow','tex') if a in q}; d=q.get('inset',0)
            quad=lambda a,b,c_,d_,col,**kk:P.append(part([a,b,c_,d_],[[0,1,2],[0,2,3]],np.tile(np.cross(np.subtract(b,a),np.subtract(d_,a))/max(np.linalg.norm(np.cross(np.subtract(b,a),np.subtract(d_,a))),1e-9),(4,1)),col,**kk))
            if not d: quad((x0,y0,z),(x1,y0,z),(x1,y1,z),(x0,y1,z),q['c'],**k); continue
            f=q.get('fw',.05); fc=q.get('frame',q['c']); fk=dict(rough=q.get('fr',.6),tex=q.get('ft',0)); X0,X1,Y0,Y1=x0+f,x1-f,y0+f,y1-f
            for a,b,c_,d_ in(((x0,y0),(x1,y0),(X1,Y0),(X0,Y0)),((x1,y0),(x1,y1),(X1,Y1),(X1,Y0)),((x1,y1),(x0,y1),(X0,Y1),(X1,Y1)),((x0,y1),(x0,y0),(X0,Y0),(X0,Y1))): quad((*a,z),(*b,z),(*c_,z),(*d_,z),fc,**fk)
            for a,b in(((X0,Y0),(X1,Y0)),((X1,Y0),(X1,Y1)),((X1,Y1),(X0,Y1)),((X0,Y1),(X0,Y0))): quad((*a,z),(*b,z),(*b,z-d),(*a,z-d),fc,**fk)
            quad((X0,Y0,z-d),(X1,Y0,z-d),(X1,Y1,z-d),(X0,Y1,z-d),q['c'],**k)
    return join(P)
RED='#b3131b'; CRM='#ecdcb4'
def bus():
    L=4.3; W=1.18; pr=dict(rough=.22); g=dict(c='#0d1317',inset=.03,frame='#0a0a0b',fw=.028,fr=.7,rough=.05); n=7; z0,z1=-3.55,3.95; e=np.linspace(z0,z1,n+1); U=[-L+.16]; 
    for a,b in zip(e[:-1],e[1:]): U+=[a+.05,b-.05]
    U+=[L-.16]; V=[.34,.62,.98,1.24,2.02,2.22,2.50,2.72,3.50,3.86]; P=[]
    def side(i,j):
        win=i%2==1; row=V[j]
        if win and j in(3,7): return g
        return dict(c=CRM if j==5 else '#1a1a1c' if j==0 else RED,**pr)
    s=wall(np.array(U),V,side); P+=[move(s,W,0,0,rot=(0,np.pi/2,0)),move(s,-W,0,0,rot=(0,-np.pi/2,0))]
    def back(i,j):
        if j==7 and 1<=i<=3: return dict(g,fw=.03) if i==2 else dict(c=RED,**pr)
        if i==2 and j==3: return g
        return dict(c=CRM if j==5 else '#1a1a1c' if j==0 else RED,**pr)
    b=wall([-W+.16,-.92,-.82,.82,.92,W-.16],V,back); P.append(move(b,0,0,L))
    def front(i,j): return dict(g,inset=.02) if i==1 and j in(3,7) else dict(c=CRM if j==5 else '#1a1a1c' if j==0 else RED,**pr)
    P.append(move(wall([-W+.16,-.98,.98,W-.16],V,front),0,0,-L,rot=(0,np.pi,0)))
    for sx in(-1,1):
        for sz in(-1,1): # rounded corners
            a=np.linspace(0,np.pi/2,6); rows=[.34,.62,.98,2.22,2.50,3.86]; col=np.array([[hexc(CRM if (2.22<=y<2.5) else '#1a1a1c' if y<.6 else RED)]*6 for y in rows]); 
            for y0,y1,cc in((.34,.62,'#1a1a1c'),(.62,2.22,RED),(2.22,2.5,CRM),(2.5,3.86,RED)): P.append(grid(np.array([[[sx*(W-.16+.16*np.cos(t)),y,sz*(L-.16+.16*np.sin(t))] for t in a] for y in(y0,y1)]),cc,80,flip=sx*sz<0,**pr))
    P.append(move(rbox(2*W,.34,2*L,.16,RED,4,**pr),0,3.90,0)); P.append(move(rbox(2*W-.5,.05,2*L-.6,.02,'#e6dcc6',1,rough=.6),0,4.08,0))
    P+=[move(rbox(2*W+.02,.05,2*L-.3,.012,'#101011',1,rough=.7),0,y,0) for y in(.99,)]
    for z in(-2.65,2.35): P+=both(join(move(lathe([(0,-.002),(.50,-.002),(.50,.002),(0,.002)],'#060607',28,40,rough=.95),W+.001,.46,z,rot=(0,0,np.pi/2)))); P+=both(move(wheel(.44,.24,'#8f949b'),W-.09,.44,z)); P+=lipring(.50,z,W+.012,'#101011',.46,.018,rough=.6)
    lamp=lambda c,gw,r=.055:join(move(disc(r*1.25,CR,18,'z',.012,**ch),0,0,0),move(disc(r,c,18,'z',.03,rough=.08,glow=gw),0,0,.006))
    P+=both(join(move(lamp('#d0120c',.75,.065),W-.24,1.55,L),move(lamp('#ff8f1c',.15,.06),W-.24,1.38,L),move(lamp('#d0120c',.75,.065),W-.24,1.21,L),move(lamp('#e9e9e4',.1,.05),W-.24,1.06,L)))
    P+=[move(rbox(2.2,.17,.12,.03,'#141415',2,rough=.6),0,.47,L+.04),move(rbox(2.2,.20,.14,.04,'#141415',2,rough=.6),0,.47,-L-.04),move(rbox(.66,.15,.02,.006,'#f2b90f',1,rough=.5),0,.76,L+.012)]+[move(rbox(.034,.075,.004,.001,'#111',1),-.26+i*.058,.76,L+.024) for i in range(10) if i not in(2,5)]
    P+=[move(rbox(1.2,.020,.02,.004,'#0a0a0b',1),0,1.0+i*.045,L+.008) for i in range(4)]+[move(rbox(1.72,.28,.03,.01,'#080808',1,rough=.25),0,2.36,L+.012),move(rbox(1.72,.28,.03,.01,'#080808',1,rough=.25),0,2.36,-L-.012)]
    P+=both(join(move(rot_(lamp('#fff4d8',.35,.095)),.84,.82,-L),move(rot_(lamp('#ff9a1f',.15,.05)),.60,.82,-L),tube(bez((W-.05,2.15,-L+.05),(W+.22,2.2,-L-.15),(W+.20,1.95,-L-.22),n=8),.014,'#111',6,rough=.6),move(rbox(.17,.30,.04,.02,'#151516',2,rough=.4),W+.20,1.82,-L-.22)))
    P+=[tube(np.array([(x,1.27,-L-.02),(x+.35,1.62,-L-.02)]),.009,'#0a0a0a',5) for x in(-.62,.12)]+[move(rbox(.02,1.5,.02,.005,'#0a0a0b',1),-.02,1.62,-L-.004)]
    return join(P)
def rot_(p): return move(p,rot=(0,np.pi,0))
def scooter(c,box=None):
    pk=dict(rough=.16); P=[]
    body_=lambda st:grid(np.array([[[w*np.sign(np.cos(a))*abs(np.cos(a))**.7,y+h*np.sign(np.sin(a))*abs(np.sin(a))**.7,z] for a in np.linspace(0,2*np.pi,18,endpoint=False)] for z,y,w,h in st]),c,60,wrap=True,flip=True,**pk)
    P+=[body_([(.02,.50,.01,.01),(.03,.50,.13,.13),(.14,.53,.175,.17),(.34,.57,.185,.17),(.56,.62,.165,.14),(.74,.68,.11,.09),(.80,.70,.05,.04),(.805,.70,.005,.005)])]
    ap=lambda dz,fl,cc:grid(np.array([[[x*w,y,z+dz+.10*x*x] for x in np.linspace(-1,1,11)] for y,z,w in((.36,-.33,.20),(.46,-.39,.23),(.62,-.44,.235),(.78,-.47,.215),(.90,-.485,.17),(.97,-.49,.10))]),cc,60,flip=fl,**pk); P+=[ap(0,False,c),ap(.02,True,'#1d1e21')]
    P+=[move(rbox(.36,.05,.46,.02,'#1b1c1f',1,rough=.8),0,.355,-.13),move(ell(.17,.055,.36,'#141416',20,e=.75,rough=.55),0,.775,.36),rod((0,.97,-.47),(0,.33,-.60),.024,'#2a2b2f',10,rough=.4,metal=.6),tube(np.array([(-.34,1.02,-.33),(-.22,1.03,-.40),(0,1.02,-.44),(.22,1.03,-.40),(.34,1.02,-.33)]),.014,'#17181a',8,rough=.5),move(ell(.17,.085,.10,c,18,**pk),0,1.0,-.45),move(ell(.085,.06,.04,'#fff4d8',16,rough=.05,glow=.35),0,.985,-.53)]
    P+=both(join(rod((.30,1.022,-.36),(.385,1.018,-.30),.019,'#0d0d0e',9,rough=.8),tube(bez((.24,1.03,-.39),(.27,1.15,-.40),(.31,1.20,-.40),n=6),.006,'#111',5),move(ell(.055,.04,.012,'#141416',14,rough=.3),.33,1.215,-.40),move(ell(.05,.035,.03,'#ff8f1c',12,rough=.1,glow=.12),.165,.63,.70)))
    P+=[move(ell(.085,.045,.035,'#d0120c',14,e=.8,rough=.08,glow=.8),0,.72,.785),move(rbox(.17,.12,.01,.004,'#e9e9e4',1,rough=.5),0,.50,.80,rot=(-.25,0,0)),move(rbox(.19,.26,.02,.01,'#141416',1,rough=.8),0,.52,.785,rot=(-.25,0,0)),tube(np.array([(.17,.30,.05),(.185,.29,.30),(.19,.33,.66)]),.034,'#4a4c50',10,rough=.4,metal=.8)]
    for z in(-.66,.52): P+=[ring(.175,.055,'#141416',30,10,rough=.9),move(rot_(disc(.125,'#8f949b',20,'x',.07,rough=.35,metal=.9)),0,0,0)]; P[-2]=move(P[-2],0,.23,z); P[-1]=move(P[-1],0,.23,z)
    P+=[grid(np.array([[[w*.065,.23+.255*np.sin(a),-.66+.255*np.cos(a)] for w in(-1,-.5,0,.5,1)] for a in np.linspace(.5,2.5,12)]),c,60,**pk),grid(np.array([[[w*.065,.23+.25*np.sin(a),-.66+.25*np.cos(a)] for w in(-1,-.5,0,.5,1)] for a in np.linspace(.5,2.5,12)]),'#111',60,flip=True)]
    bx=dict(rough=.75)
    if box: P+=[move(rbox(.48,.46,.44,.035,box,2,**bx),0,1.075,.68),move(rbox(.495,.05,.455,.02,'#1b1c1f',2,**bx),0,1.295,.68)]+[move(rbox(.03,.47,.45,.01,'#1b1c1f',1,rough=.9),x,1.075,.68) for x in(-.13,.13)]
    return join(P)
