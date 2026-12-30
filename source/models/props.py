from city import *; from people import reduce
def uvpart(p,uv): p['uv']=np.asarray(uv,float); return p
def cards(C,N,S,cell,r,col): # leaf cards: centre, facing normal, size, atlas cell
    V=[];Nn=[];T=[];U=[];K=[]
    for c,n,s in zip(C,N,S):
        n=n/np.linalg.norm(n); q=r.standard_normal(3); u=np.cross(n,q); u/=np.linalg.norm(u); w=np.cross(n,u); o=len(V)*4; V.append([c+(-u-w)*s,c+(u-w)*s,c+(u+w)*s,c+(-u+w)*s]); Nn+=[n]*4; T+=[[o,o+1,o+2],[o,o+2,o+3]]; x0,x1,y0,y1=cell[r.integers(len(cell))]; U+=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]; K+=[hexc(col)*r.uniform(.72,1.12)]*4
    p=part(np.concatenate(V),T,Nn,np.array(K),.7); return uvpart(p,U)
LEAF=[(0,2/3,.5,1),(0,2/3,0,.5)]; FROND=(2/3,1,0,1)
def tree(seed=1,red=False):
    r=R_(seed); B='#4e3d30'; P=[tube(bez((0,0,0),(.1,1.6,.05),(.15,3.4,0),n=8),np.linspace(.23,.15,8),B,11,rough=.95,tex='bark'),move(lathe([(.290,0),(.276,.45),(.268,.92),(.240,.935)],'#d9d3c6',16,60,rough=.9,tex='plaster'),.022),move(lathe([(.274,.925),(.270,1.0),(.266,1.13),(.19,1.15)],'#8a3a26',16,60,rough=.9,tex='plaster'),.032)]; tips=[]
    for i in range(8): a=i*.785+r.random()*.5; q=np.array([.15+r.uniform(1.2,1.9)*np.cos(a),4.5+r.random()*1.3,r.uniform(1.2,1.9)*np.sin(a)]); P.append(tube(bez((.15,3.2+.1*i,0),(.15+.7*np.cos(a),4.1,.7*np.sin(a)),q,n=6),np.linspace(.11,.035,6),B,7,rough=.95,tex='bark')); tips.append(q)
    C=[];N=[];S=[]; top=np.array([.15,4.9,0])
    for i in range(250): t=tips[i%len(tips)]+[0,.1,0]; d=r.standard_normal(3)*[.84,.52,.84]; c=t+d; n=c-(top-[0,1.0,0]); C.append(c); N.append(n+r.standard_normal(3)*.55*np.linalg.norm(n)); S.append(r.uniform(.36,.58))
    lv=cards(C,N,S,LEAF,r,'#ffffff'); ce=np.array(C).repeat(4,0)-(top-[0,1.2,0]); lv['raw']=ce/np.linalg.norm(ce,axis=1,keepdims=True)*.5+.5; lv['ao']=np.clip(.35+.65*(np.linalg.norm(ce/[2.4,2.0,2.4],axis=1)),.3,1); return join(P),lv
def palm(seed=2):
    r=R_(seed); y=np.linspace(0,1,14); pts=np.stack([1.1*y**2,7.2*y,.15*np.sin(y*3)],1); P=[tube(pts,np.linspace(.20,.12,14)*(1+.10*(np.arange(14)%2)),'#6f6255',10,ang=25,rough=.95,tex='bark')]; top=pts[-1]; V=[];T=[];U=[];K=[];N=[]
    for i in range(19):
        a=i*2.4+r.random()*.3; e=r.uniform(-.15,1.05); L=r.uniform(2.5,3.2); d=np.array([np.cos(a),0,np.sin(a)]); sd=np.array([-np.sin(a),0,np.cos(a)]); o=len(V); k=hexc('#ffffff')*r.uniform(.7,1.1)*(np.array([1.25,1.05,.6]) if e<.0 else 1)
        for j,u in enumerate(np.linspace(0,1,8)): c=top+d*L*u*np.cos(e*(1-u*.2))+np.array([0,1,0])*(np.sin(e)*L*u-1.35*L*u*u*.62); dr=.10*np.sin(u*3.1); V+=[c-sd*.36+[0,-dr*2,0],c,c+sd*.36+[0,-dr*2,0]]; U+=[[FROND[0]+.004,u*.97+.01],[.8333,u*.97+.01],[FROND[1]-.004,u*.97+.01]]; K+=[k]*3; N+=[np.array([0,1,0])*.8+d*.4]*3
        for j in range(7):
            for q in(0,1): s=o+j*3+q; T+=[[s,s+1,s+4],[s,s+4,s+3]]
    N=np.array(N); lv=uvpart(part(V,T,N/np.linalg.norm(N,axis=1,keepdims=True),np.array(K),.6),U); lv['ao']=np.ones(len(V))*.9; lv['raw']=lv['n']*.5+.5; P+=[move(ell(.13,.16,.13,'#7a5a2a',10,rough=.6),*(top+[.2*np.cos(a),-.22,.2*np.sin(a)])) for a in(0,1.3,2.5,3.9,5.1)]; return join(P),lv
def lamp(): m=dict(rough=.45,metal=.6); return join(move(lathe([(.17,0),(.17,.35),(.10,.45),(.085,.9),(.075,6.6),(.05,6.8),(0,6.82)],'#53606a',12,30,**m),0,0,0),tube(bez((0,6.6,0),(.2,7.15,0),(1.7,7.2,0),n=9),.035,'#53606a',7,**m),move(rbox(.62,.09,.22,.035,'#8b949b',2,rough=.4,metal=.5),1.85,7.18,0),bx(.46,.02,.15,'#fff1cf',1.88,7.13,0,glow=.9),*[bx(.30,.42,.02,c,.0,2.3+i*.0,z,rough=.8) for i,(c,z) in enumerate([('#d8d2c2',.10)])])
def pole(): # utility pole with a tangle of cables running along the street, 18 m span
    r=R_(3); P=[move(lathe([(.14,0),(.12,5),(.10,8.2),(0,8.22)],'#8d8a82',12,40,rough=.9,tex='concrete'),0,0,0)]+[bx(1.3,.09,.09,'#5b5d60',.1,y,0,rough=.6,metal=.5) for y in(7.7,7.1)]+[move(rbox(.42,.62,.34,.03,'#7e8a8c',1,rough=.6),.30,4.6,0),move(rbox(.30,.40,.22,.02,'#a7aaa4',1,rough=.6),.24,2.1,.05)]
    for i in range(9): x=r.uniform(-.45,.65); y=r.choice([7.72,7.12,6.3,6.0]); s=r.uniform(.35,1.1); z=np.linspace(0,18,15); P.append(tube(np.stack([x+.12*np.sin(z*.6+i),y-s*4*(z/18)*(1-z/18),-z],1),r.choice([.012,.018,.026]),'#0d0d0e',4,caps=False,rough=.7))
    P+=[tube(np.array([(.1+.2*np.cos(t),6.15+.16*np.sin(t)*1.2,.05*t/6) for t in np.linspace(0,12,30)]),.012,'#0d0d0e',4,rough=.7)]; return join(P)
def person_at(n,x,z,ry): import pickle; p,_=pickle.load(open(f'p_{n}.pkl','rb')); return move(p,x,0,z,(0,ry,0))
def tapri(): # tea stall: kettle, glasses, biscuit jars, blue sheet
    r=R_(8); w='#6d4a30'; P=[bx(.9,.95,2.5,'#2c6a86',.1,.475,0,rough=.7,tex='wood'),bx(1.06,.05,2.66,'#b9bec2',.12,.975,0,rough=.25,metal=.9,tex='steel')]+[rod((x,0,z),(x,h,z),.035,w,6,rough=.9) for x,h in((.75,2.45),(-1.35,2.85)) for z in(-1.45,1.45)]
    P+=[move(q,-1.5,2.95,0) for q in tarp(3.3,2.6,'#1c5cab',r,.10,.45,9)]+[bx(.05,1.3,2.8,'#7d8a7a',-1.4,1.9,0,rough=.9,tex='wood')]
    P+=[move(lathe([(0,0),(.17,0),(.21,.05),(.21,.16),(.15,.24),(.07,.27),(.07,.30),(.03,.33),(0,.34)],'#c9ccd0',18,35,rough=.25,metal=1.,tex='steel'),.10,1.08,-.72),tube(bez((.28,1.18,-.72),(.42,1.24,-.72),(.46,1.36,-.72),n=7),np.linspace(.03,.015,7),'#c9ccd0',8,rough=.25,metal=1.),tube(np.array([(.10,1.34+.13*np.sin(t),-.72+.14*np.cos(t)) for t in np.linspace(0,np.pi,9)]),.012,'#2a2523',6),bx(.44,.08,.44,'#17181a',.10,1.04,-.72,rough=.6),bx(.30,.015,.30,'#3f8fff',.10,1.085,-.72,glow=1.0)]
    for i in range(9): P+=[move(lathe([(0,0),(.024,0),(.031,.045)],'#8e4a18',9,rough=.15),.42,1.0,-.15+i*.105),move(lathe([(.031,.045),(.036,.085),(.033,.085)],'#dfe9e6',9,rough=.05),.42,1.0,-.15+i*.105)]
    for i,c in enumerate(('#c58a3a','#8a4a22','#d9c48c','#b33a2a')): P+=[move(lathe([(0,0),(.10,0),(.105,.03),(.105,.20),(.08,.23)],c,12,40,rough=.2),-.12,1.0,.05+i*.26),move(disc(.085,'#b0201c',12,'y',.03,rough=.4),-.12,1.245,.05+i*.26)]
    P+=[bx(.03,.42,2.6,'#a81e22',.60,.62,0,rough=.6)]+[rod((.95,0,z),(.95,.44,z),.02,w,5) for z in(-1.0,1.0)]+[bx(.30,.04,2.3,w,.98,.45,0,rough=.8,tex='wood')]; return join(P)
def flowers():
    r=R_(12); P=[bx(1.0,.72,2.2,'#6f5238',0,.36,0,rough=.9,tex='wood'),grid(np.array([[[-.5+x,.73+.02*r.random(),z] for x in(0,1.)] for z in np.linspace(-1.1,1.1,6)]),'#2d6e46',60,flip=False,rough=.9)]; C=['#e8860f','#f2b41c','#c2264a','#efe9dc','#e2700a']
    for i in range(9):
        cx,cz=-.28+(i%3)*.30,-.82+(i//3)*.78; c=C[r.integers(5)]
        for k in range(26): a=r.random()*6.28; d=r.random()**.5; P.append(move(ell(.045,.038,.045,hexc(c)*r.uniform(.75,1.1),6,rough=.95),cx+.15*d*np.cos(a),.78+.20*(1-d)+.02*r.random(),cz+.20*d*np.sin(a)))
    for z in np.linspace(-1.0,1.0,9): c=C[r.integers(2)]; P+=[move(ell(.034,.034,.034,hexc(c)*r.uniform(.8,1.1),5,rough=.95),.46,2.12-k*.062,z) for k in range(14)]
    P+=[rod((.46,0,s*1.1),(.46,2.2,s*1.1),.025,'#6d4a30',5) for s in(-1,1)]+[rod((.46,2.16,-1.1),(.46,2.16,1.1),.018,'#6d4a30',5),rod((-.45,0,0),(-.45,2.75,0),.025,'#55585c',6)]
    a=np.linspace(0,2*np.pi,17); 
    for i in range(8): sg=a[2*i:2*i+3]; f=[[[-.45+1.55*q*np.cos(t),2.78-.62*q*q-.0*q,1.55*q*np.sin(t)] for t in sg] for q in(0,.35,.7,1.)]; cc='#b3264a' if i%2 else '#e6dfcf'; P+=[grid(np.array(f),cc,60,flip=False,rough=.8,tex='cloth'),grid(np.array(f)-[0,.01,0],hexc(cc)*.75,60,flip=True,rough=.8,tex='cloth')]
    return join(P)
def arch(): # marigold gate, banana stems and mango leaves
    r=R_(5); P=[]; M=['#e8780c','#f3ab16','#e2650a','#f0b92c']; fl=lambda x,y,z,s=1.:move(ell(.075*s,.062*s,.075*s,hexc(M[r.integers(4)])*r.uniform(.78,1.08),6,ang=180,rough=.95),x,y,z)
    for d in(-1,1):
        P+=[tube(np.array([(d*1.68,0,0),(d*1.66,1.6,0),(d*1.68,3.35,0)]),[.075,.065,.055],'#7f9a4e',8,rough=.7)]
        for i in range(150): a=i*2.4; y=.12+i*.0208; P.append(fl(d*1.67+.115*np.cos(a),y,.115*np.sin(a),r.uniform(.8,1.05)))
        for k in range(5): # banana leaves
            a=k*1.26+.3; u=np.linspace(0,1,9); L=1.15; mid=np.stack([d*1.68+np.cos(a)*u*L*.55,3.3+u*L*.95-u**2.4*L*.75,np.sin(a)*u*L*.55],1); w=.17*np.sin(np.clip(u*1.08,0,1)*np.pi)**.6+.004; sd=np.array([-np.sin(a),0,np.cos(a)]); G=np.stack([mid-sd*w[:,None]-[0,.05,0],mid,mid+sd*w[:,None]-[0,.05,0]],1); P+=[grid(G,'#4f8a35',70,rough=.55),grid(G,'#6da24a',70,flip=True,rough=.55)]
    sag=lambda u,h:3.22-h*4*u*(1-u); 
    for h,z,n in((.34,.02,74),(.62,-.05,80)): P+=[fl(-1.67+3.34*u,sag(u,h)+r.uniform(-.01,.01),z,r.uniform(.8,1.05)) for u in np.linspace(0,1,n)]
    for i,u in enumerate(np.linspace(.07,.93,13)):
        L=5+(i%2)*4; P+=[fl(-1.67+3.34*u,sag(u,.34)-.09-k*.075,.02,.72) for k in range(L)]
        y=sag(u,.34)-.09-L*.075; P+=[grid(np.array([[[-1.67+3.34*u-.045*w_,y-.0-.17*q,.02],[-1.67+3.34*u+.045*w_,y-.17*q,.03]] for q,w_ in((0,.2),(.35,1),(.7,.7),(1,.02))]),'#3c7a34',70,flip=f,rough=.6) for f in(False,True)]
    return join(P)
def rangoli_uv(): return None
def seawall():
    r=R_(6); P=[bx(.55,.62,20,'#b9b1a1',.28,.31,0,rough=.92,tex='concrete'),bx(.72,.10,20,'#a59c8a',.28,.66,0,rough=.9,tex='concrete')]
    for i in range(26):
        x=1.15+r.random()*2.0; z=-10+i*.78+r.uniform(-.3,.3); y=.18-.10*(x-1.15)+r.uniform(-.1,.1); c=hexc('#7f7a72')*r.uniform(.7,1.1); q=[tube(np.array([(0,0,0),(0,.62,0)]),[.19,.13],c,7,ang=30,rough=.95)]; q=join(*[move(q[0],rot=e) for e in((0,0,0),(1.91,0,0),(1.91,2.09,0),(1.91,-2.09,0))]) if False else join(*[tube(np.array([(0,0,0),np.array(e)*.62]),[.19,.125],c,7,ang=30,rough=.95,tex='concrete') for e in((0,1,0),(.94,-.33,0),(-.47,-.33,.82),(-.47,-.33,-.82))]); P.append(move(q,x,y+.12,z,tuple(r.uniform(-1,1,3)*1.4)))
    return join(P),20
def gantry(): m=dict(rough=.5,metal=.5); P=both(join(move(lathe([(.30,0),(.30,.25),(.14,.35),(.12,7.2),(0,7.22)],'#565f66',12,30,**m),6.35,0,0),bx(.7,.55,.7,'#8a857b',6.35,.27,0,rough=.95,tex='concrete')))+[rod((-6.35,y,z),(6.35,y,z),.045,'#565f66',7,**m) for y,z in((6.9,-.22),(6.9,.10),(6.2,-.22))]+[rod((x,6.2 if i%2 else 6.9,z),(x+.9,6.9 if i%2 else 6.2,z),.02,'#565f66',5,**m) for i,x in enumerate(np.arange(-6.3,6.3,.9)) for z in(-.22,)]+[bx(8.24,2.24,.10,'#22262a',0,5.75,.02,rough=.6)]; return join(P)
def bridge():
    C='#8d877c'; S='#5b6a72'; m=dict(rough=.6,metal=.3); P=[bx(64,.5,6.2,C,0,7.25,0,rough=.95,tex='concrete')]+[bx(64,1.25,.22,S,0,8.0,s*3.0,**m) for s in(-1,1)]+[bx(64,.12,.42,S,0,y,s*3.0,**m) for s in(-1,1) for y in(7.4,8.62)]+[bx(.12,1.15,.36,S,x,8.0,s*3.02,**m) for x in np.arange(-31,31.1,1.55) for s in(-1,1)]+[bx(1.5,7.1,5.2,C,s*9.8,3.55,0,rough=.95,tex='concrete') for s in(-1,1)]+[bx(2.3,.6,6.0,C,s*9.8,6.75,0,rough=.95,tex='concrete') for s in(-1,1)]; return join(P)
def train():
    P=[]
    for k in(-1,0,1):
        x=k*15.7; b=[move(rbox(15.2,2.75,3.1,.22,'#c9ccd2',2,rough=.3,metal=.5,tex='paint'),x,2.15,0),bx(15.24,.42,3.13,'#6b3f97',x,1.15,0,rough=.35),bx(15.24,.14,3.13,'#d0862a',x,1.42,0,rough=.35),bx(15.24,.20,3.13,'#6b3f97',x,3.22,0,rough=.35),bx(15.0,.5,2.7,'#17181a',x,.55,0,rough=.8)]
        for i in range(8): dr=i%3==1; b+=[bx(1.5 if dr else 1.25,1.95 if dr else .85,3.16,'#0e1316',x-6.4+i*1.83,2.0 if dr else 2.42,0,rough=.08 if not dr else .9)]
        P+=b
    return join(P)
def pav(): # vada pav, about life size x4
    bun=lathe([(0,0),(.150,0),(.172,.02),(.176,.045),(.165,.062),(0,.062)],'#d9b27a',22,60,rough=.7); top=lathe([(.168,.118),(.180,.135),(.176,.17),(.145,.215),(.085,.240),(0,.248)],'#b8742a',22,70,rough=.38); y=top['v'][:,1]; top['c']=hexc('#dcb277')+(hexc('#a65f1f')-hexc('#dcb277'))*np.clip((y-.125)/.05,0,1)[:,None]*(.85+.3*noise3(top['v'],16)[:,None]); v=ell(.162,.052,.162,'#c9861f',22,rough=.75); n=noise3(v['v'],38,3,3)-.4; v['v']+=v['n']*(n*.03)[:,None]; v['c']=hexc('#d8961f')*(.65+.7*noise3(v['v'],30,2,5))[:,None]; ch=tube(bez((.02,.13,-.20),(.10,.13,-.23),(.21,.16,-.12),n=9),np.array([.004,.012,.015,.016,.016,.014,.012,.009,.004]),'#3f8a2a',8,rough=.25); g=ell(.150,.012,.150,'#4d8a34',16,rough=.7); return join(bun,move(v,0,.092,0),move(g,0,.066,0),top,ch)
def tray(): return lathe([(0,0),(.30,0),(.33,.03),(.345,.032),(.345,.022),(.33,.018),(.31,-.008),(0,-.01)][::-1],'#c7cad0',30,35,rough=.40,metal=1.,tex='steel')
if __name__=='__main__':
    import pickle; from view import view; from PIL import Image; I=[]
    N=['walk0','walk1','walk2','walk3','walk4','fan0','fan1','mate','spit']; P=[]
    for i,n in enumerate(N): P.append(person_at(n,i*1.0,0,0))
    def sh(o,res=(950,600),**q): view({'a':(o['v'],o['t'],o['c'])},'/tmp/a.png',res=res,spp=16,sun=(.6,1.1,-.6),**q); I.append(Image.open('/tmp/a.png').convert('RGB'))
    sh(join(P),res=(1900,520),d=(-.12,.15,-1),c=(4,1.02,0),size=9.2); a=arch(); print('arch',len(a['t'])); s=join(a,move(tapri(),4.2,0,0,(0,-.9,0)),move(flowers(),7.6,0,0,(0,-.9,0)),move(join(*tree()),-5,0,0),move(join(*palm()),11,0,0),move(pav(),0,.0,2,None,3),move(lamp(),13.5,0,0)); sh(s,res=(1900,680),d=(-.15,.22,1),c=(3.6,3.2,0),size=22)
    w=Image.new('RGB',(1900,1200)); w.paste(I[0],(0,0)); w.paste(I[1],(0,520)); w.save('h2.png')
