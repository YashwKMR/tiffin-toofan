from cars import *; import kit as K
R_=np.random.default_rng
F2=(0,np.pi/2,0) # a wall's x runs along -z and it faces +x
def quad(a,b,c,d,col,**k): n=np.cross(np.subtract(b,a),np.subtract(d,a)); n=n/max(np.linalg.norm(n),1e-9); return part([a,b,c,d],[[0,1,2],[0,2,3]],np.tile(n,(4,1)),col,**k)
def bx(w,h,d,c,x=0,y=0,z=0,rot=None,**k): # sharp box, cheap
    V=[];N=[];T=[]
    for ax in range(3):
        for s in(-1,1):
            u,v=np.eye(3)[(ax+1)%3],np.eye(3)[(ax+2)%3]; n=np.eye(3)[ax]*s; q=[n+u*a+v*b for a,b in((-1,-1),(1,-1),(1,1),(-1,1))]; q=q if s>0 else q[::-1]; o=len(V)*4; V.append(q); N+=[n]*4; T+=[[o,o+1,o+2],[o,o+2,o+3]]
    return move(part(np.concatenate(V)*np.array([w,h,d])/2,T,N,c,**k),x,y,z,rot)
PAL=['#c39a7c','#d9bd86','#8fb0a8','#c9a09a','#aab48f','#d8caa6','#97abbe','#b88a74']; CL=['#a83c5e','#3f639f','#c2983a','#35796c','#b05a33','#ddd8cc','#6d4778','#ddd8cc']
def cloth(w,h,c,r): u=np.linspace(-.5,.5,5); P=np.array([[[.03*np.sin(a*9+r.random()*6)*(1-y),-(1-y)*h,a*w] for a in u] for y in(1,.66,.33,0)]); return [grid(P,c,80,rough=.9,tex='cloth'),grid(P,c,80,flip=True,rough=.9,tex='cloth')]
def tarp(w,d,c,r,sag=.10,drop=.35,seg=7): # sagging awning, slopes towards +x
    u=np.linspace(-.5,.5,seg); P=np.array([[[x*d,-x*drop-sag*np.sin(np.pi*x)*(.6+.4*np.cos(a*12.)),a*w] for a in u] for x in np.linspace(0,1,5)]); return [grid(P,c,60,flip=False,rough=.62,tex='tarp'),grid(P-[0,.012,0],hexc(c)*.8,60,flip=True,rough=.8,tex='tarp')]
def block(w,fl,c,style='chawl',seed=0,trim='#e2d6bf',lo=False,depth=6.,skin='plaster',roof='flat',louvres=False):
    r=R_(seed); nb=max(2,round(w/2.5)); b=w/nb; G=3.5; fh=3.15; H=G+fh*(fl-1); cc=hexc(c); P=[]; U=[-w/2]; m=.52 if style!='deco' else .34
    for i in range(nb): U+=[-w/2+i*b+m,-w/2+(i+1)*b-m]+([-w/2+(i+1)*b-.0001] if i<nb-1 else [])
    U+=[w/2]; U=sorted(set(np.round(U,4))); bal=style=='chawl'; V=[G]; [V.extend([G+fh*f+(.10 if bal else .95),G+fh*f+2.38,G+fh*(f+1)]) for f in range(fl-1)]; mid=lambda i:(U[i]+U[i+1])/2; op=lambda i:abs(((mid(i)+w/2)/b)%1-.5)<.12 and U[i+1]-U[i]>.5
    glassy=['#0e1417','#121a1e','#0c1114','#1b1713']; 
    def cell(i,j):
        if op(i) and j%3==1:
            lit=r.random(); return dict(c='#e2a24c' if lit<.09 else pick_(r,['#6b5a49','#7d6a52','#8a4a3a','#4d6a62']) if lit<.30 else pick_(r,glassy),glow=.35 if lit<.09 else 0,rough=.12 if lit>=.30 else .8,inset=0 if lo else .17,frame=trim if style!='chawl' else pick_(r,['#5b3b27','#3d5a50','#6b4a31']),fw=.07,ft='wood',tex='wood' if .09<=lit<.30 else 0)
        return dict(c=cc*(1+.05*(((i*7+j*13)%5)/4-.5)),rough=.9,tex=skin)
    P.append(move(wall(np.array(U),np.array(V),cell),0,0,0,F2)); f0=dict(rough=.92,tex=skin); wd=dict(rough=.8,tex='wood')
    P+=[quad((0,G,-w/2),(-depth,G,-w/2),(-depth,H,-w/2),(0,H,-w/2),cc*.92,**f0),quad((-depth,G,w/2),(0,G,w/2),(0,H,w/2),(-depth,H,w/2),cc*.92,**f0),quad((-depth,H,w/2),(0,H,w/2),(0,H,-w/2),(-depth,H,-w/2),'#8f877b',rough=.92,tex='concrete'),quad((0,0,-w/2),(-depth,0,-w/2),(-depth,G,-w/2),(0,G,-w/2),cc*.8,**f0),quad((-depth,0,w/2),(0,0,w/2),(0,G,w/2),(-depth,G,w/2),cc*.8,**f0)]
    P+=[bx(.42,.85,w,cc*.97,-.10,H+.42,0,**f0),bx(.55,.10,w+.05,trim,-.06,H+.88,0,**f0),bx(.34,.16,w,trim,.08,G-.02,0,**f0)] # parapet, cornices
    P+=[bx(.42,.85,.25,cc*.9,-depth/2,H+.42,s*(w/2-.12),**f0) if False else bx(depth,.85,.22,cc*.9,-depth/2,H+.42,s*(w/2-.11),**f0) for s in(-1,1)]
    for f in range(fl-1):
        y=G+fh*f
        if bal:
            P+=[bx(1.15,.13,w-.12,trim,.52,y+.05,0,**f0),bx(.07,.07,w-.12,'#4a3324',1.05,y+1.02,0,**wd),bx(.05,.05,w-.12,'#4a3324',1.05,y+.24,0,**wd)]
            P+=[bx(.09,fh-.1 if f<fl-1 else 1.,.09,'#4a3324',1.05,y+fh/2,z,**wd) for z in np.linspace(-w/2+.12,w/2-.12,nb+1)]
            if not lo: P+=[bx(.028,.74,.028,'#5b4030',1.05,y+.63,z,rough=.8) for z in np.arange(-w/2+.25,w/2-.2,.19)]
            for i in range(nb):
                z=-w/2+(i+.5)*b
                if r.random()<.62: 
                    for k in range(r.integers(2,5)): P+=[move(q,1.13,y+1.02,z-b*.4+k*.42) for q in cloth(r.uniform(.3,.42),r.uniform(.45,.85),pick_(r,CL),r)]
                if not lo and r.random()<.3: P.append(move(ell(.16,.20,.16,'#3c6b33',7,rough=.9),.95,y+1.22,z+.7))
        else:
            for i in range(nb):
                z=-w/2+(i+.5)*b; P.append(bx(.52 if style=='deco' else .42,.07,b-m*1.5,trim,.22,y+2.46,z,**f0)) # sunshade
                if not lo and style!='deco': P+=[bx(.02,1.36,.02,'#2c2a28',.03,y+1.66,z+q,rough=.6) for q in np.linspace(-(b/2-m)+.12,(b/2-m)-.12,5)]+[bx(.02,.02,b-2*m-.1,'#2c2a28',.03,y+q,z,rough=.6) for q in(1.3,1.7,2.1)]
                if r.random()<(.38 if style!='deco' else .2): P+=[bx(.34,.52,.80,'#c9c8c2',.24,y+.55,z+.2,rough=.6)]+([] if lo else [move(disc(.19,'#5c5d5e',12,'x',.01,rough=.7),.42,y+.55,z+.05),tube(np.array([(.1,y+.4,z+.65),(.12,y-.6,z+.75),(.06,y-1.4,z+.72)]),.018,'#ddd',4)])
    if style=='deco': # rounded balconies with streamlined bands
        for f in range(fl-1):
            y=G+fh*f
            for z0 in((-w/2+b*.5,w/2-b*.5) if nb>3 else (0,)):
                a=np.linspace(-np.pi/2,np.pi/2,11 if not lo else 6); rr=b*.62; ring_=lambda R,yy:np.array([[max(0,np.cos(t))*R*.95,yy,z0+np.sin(t)*R] for t in a]); P+=[grid(np.array([ring_(rr,y+.02),ring_(rr,y+.98)]),cc*1.03,80,**f0),grid(np.array([ring_(rr-.1,y+.02),ring_(rr-.1,y+.98)]),cc*.8,80,flip=True,**f0),grid(np.array([ring_(rr,y+.98),ring_(rr-.1,y+.98)]),trim,80,**f0),grid(np.array([ring_(rr,y+.02),ring_(0,y+.02)]),cc*.75,80,flip=True,**f0)]+[grid(np.array([ring_(rr+.03,y+q),ring_(rr+.03,y+q+.10)]),trim,80,**f0) for q in(.22,.52,.82)]
        P+=[bx(.9,2.6,1.6,cc,-.35,H+1.6,0,**f0)]+[bx(1.0,2.9,.16,trim,-.30,H+1.75,q,**f0) for q in(-.62,0,.62)]
    # shops at street level: lit, stocked recesses, shutters and counters
    for i in range(nb):
        z=-w/2+(i+.5)*b; hw=b/2-.147; k=r.random(); sh='#5f6468' if r.random()<.5 else pick_(r,['#35607a','#6d3a2c','#3f6b57'])
        P+=[bx(.34,G,.28,cc*.72,-.02,G/2,z-b/2,**f0)]
        if k<.24: # closed shutter
            ys=np.linspace(.05,3.0,30 if not lo else 2); P.append(grid(np.array([[[.01,y,z-hw],[.01,y,z+hw]] for y in(.05,1.5,3.0)]),sh,20,rough=.5,metal=.15,tex='shutter')); P.append(bx(.05,.07,2*hw,'#3a3d40',.03,.09,z,rough=.5,metal=.5))
        else:
            D=1.5; wl=pick_(r,['#c9b48c','#a9c0b8','#d8cdb6','#b98f6b']); g=dict(rough=.9,glow=.30)
            P+=[quad((-D,.05,z+hw),(-D,.05,z-hw),(-D,3.0,z-hw),(-D,3.0,z+hw),wl,**g),quad((-D,.05,z-hw),(0,.05,z-hw),(0,3.0,z-hw),(-D,3.0,z-hw),hexc(wl)*.8,**g),quad((0,.05,z+hw),(-D,.05,z+hw),(-D,3.0,z+hw),(0,3.0,z+hw),hexc(wl)*.8,**g),quad((-D,3.0,z-hw),(0,3.0,z-hw),(0,3.0,z+hw),(-D,3.0,z+hw),hexc(wl)*.7,**g),quad((-D,.06,z-hw),(-D,.06,z+hw),(0,.06,z+hw),(0,.06,z-hw),'#6b6058',rough=.5)]
            P.append(bx(.10,.05,1.0,'#fff3cf',-.75,2.9,z,glow=1.2)) # tube light
            for q in range(4):
                y=.75+q*.55; P.append(bx(.34,.035,2*hw-.1,'#7a5a3c',-D+.2,y,z,rough=.8,glow=.12)); u=z-hw+.1
                while u<z+hw-.12: a=r.uniform(.10,.30); h=r.uniform(.12,.38); (None if lo else P.append(bx(.22,h,a*.92,hexc(pick_(r,CL+['#d8c9a0','#9b3b2a','#3f7a4a']))*r.uniform(.7,1.05),-D+.2,y+h/2+.02,u+a/2,rough=.6,glow=.18))); u+=a
            P.append(bx(.5,.92,2*hw*.62,pick_(r,['#7a5638','#9aa3a6','#5d7f86']),-.28,.5,z+(.22 if k<.6 else -.22)*b,rough=.5,tex='wood')); P.append(grid(np.array([[[.012,y,z-hw],[.012,y,z+hw]] for y in(2.74,3.0)]),sh,30,rough=.5,metal=.15,tex='shutter')) # shutter rolled up under the lintel
        P.append(bx(.24,.54,b*.97,'#2b2622',.14,3.32,z,rough=.8)) # box behind the painted shop board
        if r.random()<.72: P+=[move(q,.05,3.02,z) for q in tarp(b*.96,r.uniform(1.2,1.9),pick_(r,['#1f5fa8','#1f5fa8','#b9542a','#d9cfb8','#2c7a5a','#8c2a3a']),r)]+[rod((.05,3.0,z+s*b*.46),(1.3,2.62,z+s*b*.46),.016,'#77797c',5,rough=.5,metal=.7) for s in(-1,1)]
    if not lo:
        P+=[rod((.09,.2,z),(.09,H-.1,z),.05,'#8a8379',6,rough=.8) for z in(-w/2+.10,w/2-b-.06)]
        for k in range(3): z0,z1=r.uniform(-w/2,0),r.uniform(0,w/2); y=G+r.uniform(-.25,.2); P.append(tube(np.array([(.12+.05*np.sin(t*3),y-.35*np.sin(t*np.pi)*r.random(),z0+(z1-z0)*t) for t in np.linspace(0,1,9)]),.013,'#111',4,rough=.7))
    for k in range(r.integers(1,3)): z=r.uniform(-w/2+1,w/2-1); P.append(move(lathe([(0,0),(.62,0),(.66,.1),(.66,.9),(.55,1.12),(.2,1.22),(0,1.25)],'#17191c',12 if not lo else 6,50,rough=.55),-1.8-r.random()*2,H+.02,z))
    if r.random()<.55: P+=[move(q,-3.4,H+2.0,r.uniform(-w/4,w/4)) for q in tarp(3.4,3.0,'#1d5fb0',r,.06,.4)]+[bx(2.6,1.7,3.0,'#8f8577',-2.2,H+.85,r.uniform(-w/4,w/4),**f0)]
    if roof=='tile': # sloping Mangalore-tile roof with deep eaves
        e=.95 if bal else .55; yb=H+.18; yt=H+2.35; xm=-depth*.5
        P+=[quad((e,yb,w/2+.2),(e,yb,-w/2-.2),(xm,yt,-w/2-.2),(xm,yt,w/2+.2),'#a4563a',rough=.85,tex='tile'),quad((-depth-.4,yb,-w/2-.2),(-depth-.4,yb,w/2+.2),(xm,yt,w/2+.2),(xm,yt,-w/2-.2),'#94492f',rough=.85,tex='tile'),bx(.05,.22,w+.4,'#4a3324',e-.02,yb-.08,0,**wd),bx(e+.2,.05,w+.3,'#5a4230',(e-.2)/2,yb-.06,0,**wd),bx(.22,.16,w+.42,'#8a4430',xm,yt+.02,0,rough=.8,tex='plaster')]
        for s in(-1,1): n_=np.array([0,0,float(s)]); q=np.array([(e,yb,s*(w/2+.02)),(-depth-.4,yb,s*(w/2+.02)),(xm,yt,s*(w/2+.02))]); P.append(part(q if s<0 else q[::-1],[[0,1,2]],np.tile(n_,(3,1)),cc*.94,**f0))
    if louvres and not lo: # wooden shutters thrown open beside the windows
        for f in range(fl-1):
            for i in range(nb):
                if r.random()<.55:
                    z=-w/2+(i+.5)*b; cs=pick_(r,['#3f6b5a','#4a5f86','#6d4a30','#7d8a80'])
                    for s in(-1,1): a=r.uniform(.35,1.25); hw_=(b/2-m)*.92; P.append(move(bx(hw_,1.36,.045,cs,hw_/2,0,0,rough=.7,tex='wood'),.05,G+fh*f+1.66,z+s*(b/2-m+.01),(0,(np.pi/2-a)*(-s) if s>0 else (np.pi/2-a),0)))
    if style=='shop': P+=[bx(.12,.13,w,trim,.05,G+fh*f,0,**f0) for f in range(1,fl-1)]
    block.bays=dict(z=[round(-w/2+(i+.5)*b,3) for i in range(nb)],w=round(b,3),x=.262)
    return join(P),w,H
pick_=lambda r,a:a[r.integers(len(a))]
def arched(cw,ch,ow,oh,d,c,gc='#11161a',n=9,glow=0.,x0=0,y0=0,**k): # wall bay with a recessed arched opening, local axes like wall()
    rr=ow/2; t=np.linspace(np.pi,0,n); I=np.array([(-rr,0.)]+[(rr*np.cos(a),oh-rr+rr*np.sin(a)) for a in t]+[(rr,0.)]); O=[]
    for (x,y),a in zip(I,[None]+list(t)+[None]):
        if a is None: O.append((np.sign(x)*cw/2,0)); continue
        dx,dy=np.cos(a),np.sin(a); s=min([(cw/2)/abs(dx) if abs(dx)>1e-6 else 9e9,(ch-(oh-rr))/dy if dy>1e-6 else 9e9]); O.append((dx*s,oh-rr+dy*s))
    I=np.array(I);O=np.array(O); z=lambda q,h:np.c_[q[:,0]+x0,q[:,1]+y0,np.full(len(q),h)]; p=[grid(np.array([z(O,0),z(I,0)]),c,60,**k),grid(np.array([z(I,0),z(I,-d)]),hexc(c)*.82,60,**k)]; J=np.r_[I,I[:1]]; m=np.tile([x0,y0+oh*.45,-d],(len(J),1)); p.append(grid(np.array([z(J,-d),m]),gc,60,rough=.12,glow=glow)); return p
def turret(r,h,cone,c,rc,x=0,y=0,z=0,n=8,bands=3): return [move(lathe([(r*1.12,0),(r*1.12,.25),(r,.3)]+sum([[(r,h*(i+1)/bands-.25),(r*1.14,h*(i+1)/bands-.18),(r*1.14,h*(i+1)/bands-.04),(r,h*(i+1)/bands)] for i in range(bands)],[])+[(r*1.25,h+.05),(r*1.25,h+.25)],c,n,20,rough=.9,tex='stone'),x,y,z),move(lathe([(r*1.22,0),(r*.92,cone*.18),(r*.45,cone*.62),(.05,cone*.95),(.05,cone*1.12),(0,cone*1.13)],rc,n,30,rough=.7),x,y+h+.22,z)]
def clock(r,x,y,z,rot,c='#f2ecd8'): p=join(disc(r*1.12,'#4a3626',28,'z',.12,rough=.7),move(disc(r,c,28,'z',.05,rough=.35,glow=.25),0,0,.05),*[bx(.05*r,.20*r,.03,'#1a1310',r*.80*np.sin(a),r*.80*np.cos(a),.09,rot=(0,0,-a)) for a in np.arange(12)*np.pi/6],bx(.08*r,.55*r,.03,'#120d0b',-.10*r,.22*r,.10,rot=(0,0,.45)),bx(.06*r,.78*r,.03,'#120d0b',.20*r,.32*r,.11,rot=(0,0,-.55))); return move(p,x,y,z,rot)
def terminus(): # original high-Victorian railway terminus
    S='#b98f5c'; S2='#a27646'; D='#6f4a30'; Z='#4b565c'; W=52; P=[]; k=dict(rough=.9,tex='stone'); L=[]
    for f,(y,h,ow,oh) in enumerate(((0,4.3,2.3,3.5),(4.3,3.8,2.0,3.1),(8.1,3.4,1.7,2.6))):
        for i in range(14):
            z=-W/2+(i+.5)*W/14
            if abs(z)<6: continue
            L+=arched(W/14,h,ow,oh,.55,S if (i+f)%2 else S2,x0=z,y0=y,glow=.05 if f else .22,gc='#d59a4a' if f==0 and i%3==0 else '#12171a',**k)
    P.append(move(join(L),0,0,0,F2)); P+=[bx(.5,.32,W,D,.12,y,0,**k) for y in(4.28,8.05,11.45)]+[bx(.6,.7,W,S,-.05,12.0,0,**k),bx(9,.2,W,'#6d6a64',-4.6,11.6,0,**k),bx(.3,11.6,.3,S,-9,5.8,0)]
    P+=[quad((0,0,-W/2),(-9,0,-W/2),(-9,11.6,-W/2),(0,11.6,-W/2),S2,**k),quad((-9,0,W/2),(0,0,W/2),(0,11.6,W/2),(-9,11.6,W/2),S2,**k)]
    for z in np.arange(-W/2+W/14,W/2,W/14): P+=[bx(.42,11.4,.42,D if abs(z)<30 else S,.14,5.7,z,**k)]+turret(.16,.5,1.0,S,Z,.14,12.3,z,6,1)
    # centre: tall porch, great window, clock and dome
    C=[]; C+=arched(11.6,7.4,6.2,6.6,1.2,S,gc='#d59a4a',glow=.35,n=17,**k)
    for i in range(3): C+=arched(11.6/3,5.6,2.5,4.7,.6,S2,x0=(i-1)*11.6/3,y0=7.4,**k)
    C+=arched(11.6,5.2,4.6,4.4,.5,S,y0=13.0,gc='#6d5636',**k); P.append(move(join(C),1.6,0,0,F2)); P+=[bx(9,18.2,.4,S2,-2.9,9.1,s*5.8,**k) for s in(-1,1)]+[bx(.7,.4,12.2,D,1.7,y,0,**k) for y in(7.4,13.0,18.3)]+[clock(1.35,1.95,15.0,0,(0,np.pi/2,0))]
    P+=[move(lathe([(6.2,0),(6.2,.5),(5.4,.6),(5.4,3.6),(5.9,3.8),(5.9,4.1)],S,8,20,**k),-3.4,18.4,0)]+[move(q,-3.4,18.9,0,(0,a+np.pi/8,0)) for a in np.arange(8)*np.pi/4 for q in [move(join(arched(3.6,2.9,1.7,2.3,.3,S2,**k)),0,0,5.02)]]
    P+=[move(lathe([(5.7,0),(5.5,1.4),(4.9,3.2),(3.7,4.9),(2.2,6.1),(1.1,6.7),(1.1,8.0),(1.3,8.1),(.6,9.3),(.1,10.6),(.1,12.2),(0,12.3)],Z,8,25,rough=.65),-3.4,22.5,0)]+[move(tube(np.array([(5.75*np.cos(0),0,0),(5.55,1.4,0),(4.95,3.2,0),(3.75,4.9,0),(2.25,6.1,0),(1.15,6.7,0)]),.16,D,6,**k),-3.4,22.5,0,(0,a,0)) for a in np.arange(8)*np.pi/4]
    for z in(-5.9,5.9): P+=turret(.95,19.5,4.6,S,Z,1.5,0,z,8,5)
    for s in(-1,1):
        z=s*(W/2-4); P+=[bx(6.6,16.5,7,S,-3,8.25,z,**k)]; q=[]
        for y,h,oh in((.0,5.2,4.2),(5.2,5.2,4.2),(10.4,5.4,4.4)): q+=arched(7,h,3.6,oh,.4,S2 if y==5.2 else S,y0=y,n=13,**k)
        P+=[move(join(q),.34,0,z,F2),bx(.4,.4,7.3,D,.35,16.4,z,**k),move(lathe([(5.2,0),(4.2,1.8),(1.9,5.4),(.1,8.2),(0,8.3)],Z,4,20,rough=.65),-3,16.5,z,(0,np.pi/4,0))]+[t for dz in(-3.4,3.4) for t in turret(.62,17.2,3.2,S,Z,.2,0,z+dz,8,4)]
    return join(P),W
def market(): # stone market hall with a clock tower
    S='#a9794f'; S2='#8f5f3c'; D='#5d3a26'; Z='#7c3b2a'; W=34; k=dict(rough=.9,tex='stone'); L=[]; P=[]
    for i,z in enumerate((-12,0,12)):
        L+=arched(10.6,8.2,5.4,6.8,.8,S,x0=z,gc='#d59a4a',glow=.22,n=17,**k); L+=arched(1.4,8.2,.8,5.0,.4,S2,x0=z+6,**k)
        G_=np.array([(-5.3,8.2),(5.3,8.2),(0,13.6)]); L.append(part(np.c_[G_+[z,0],[0,0,0]],[[0,1,2]],np.tile([0,0,1.],(3,1)),S2,**k)); P+=[quad((.2,8.2,-(z-5.6)),(.2,13.9,-z),(-9,13.9,-z),(-9,8.2,-(z-5.6)),Z,rough=.8,tex='tile'),quad((.2,13.9,-z),(.2,8.2,-(z+5.6)),(-9,8.2,-(z+5.6)),(-9,13.9,-z),Z,rough=.8,tex='tile')]
    P.append(move(join(L),0,0,0,F2)); P+=[bx(.5,.35,W,D,.1,y,0,**k) for y in(8.2,)]+[quad((0,0,-W/2),(-9,0,-W/2),(-9,8.2,-W/2),(0,8.2,-W/2),S2,**k),quad((-9,0,W/2),(0,0,W/2),(0,8.2,W/2),(-9,8.2,W/2),S2,**k)]
    z=6; P+=[bx(4.6,19,4.6,S,-1.2,9.5,z,**k)]+[bx(4.9,.4,4.9,D,-1.2,y,z,**k) for y in(8.4,12.2,17.6)]+[clock(1.35,1.16,14.9,z,(0,np.pi/2,0)),clock(1.35,-1.2,14.9,z+2.36,None),clock(1.35,-1.2,14.9,z-2.36,(0,np.pi,0)),move(lathe([(3.7,0),(3.2,.9),(1.5,4.6),(.12,7.6),(.1,9.0),(0,9.1)],Z,4,20,rough=.8),-1.2,19,z,(0,np.pi/4,0))]+[t for a in(-2.2,2.2) for b in(-2.2,2.2) for t in turret(.34,3.2,1.6,S,Z,-1.2+a,17.7,z+b,6,1)]+[move(join(arched(2.2,3.4,1.1,2.6,.3,S2,**k)),1.12,8.7,z,F2)]
    return join(P),W
def mill():
    S='#8f4632'; P=[]; w=18; k=dict(rough=.92,tex='brick'); L=[]
    for i in range(6): L+=arched(3,6.4,1.7,4.6,.35,S if i%2 else '#84402d',x0=-7.5+i*3,gc='#1a2024',**k)
    P.append(move(join(L),0,.0,0,F2)); P+=[quad((0,0,-9),(-6,0,-9),(-6,6.4,-9),(0,6.4,-9),'#7a3b2a',**k),quad((-6,0,9),(0,0,9),(0,6.4,9),(-6,6.4,9),'#7a3b2a',**k)]
    for z in(-6,0,6): P+=[quad((.15,6.4,z+3),(.15,6.4,z-3),(-.4,9.0,z-3),(-.4,9.0,z+3),'#39464d',rough=.3),quad((-.4,9.0,z+3),(-.4,9.0,z-3),(-6,6.6,z-3),(-6,6.6,z+3),'#6d6f6c',rough=.8,tex='shutter'),part([(0.15,6.4,z-3),(-6,6.4,z-3),(-.4,9.0,z-3)],[[0,1,2]],np.tile([0,0,-1.],(3,1)),S,**k),part([(0.15,6.4,z+3),(-.4,9.0,z+3),(-6,6.4,z+3)],[[0,1,2]],np.tile([0,0,1.],(3,1)),S,**k)]
    P+=[move(lathe([(1.75,0),(1.6,3),(1.25,16),(1.02,27),(1.25,27.3),(1.3,28.2),(1.05,28.4),(.8,28.4)],'#98503a',18,40,**k),-9,0,3),move(lathe([(1.12,0),(1.09,1.6)],'#d8d0bd',18,40,**k),-9,23,3)]; return join(P),w
def tower(seed=1,lo=False): # half-finished high-rise behind a shop row
    p,w,H=block(15,2,'#c9b89d','shop',seed,lo=lo); P=[p]; k=dict(rough=.35); 
    for f in range(17): y=4+f*3.1; P+=[bx(9.2,.35,12.2,'#c3c6c4',-13,y,0,rough=.85,tex='concrete'),bx(8.8,2.75,11.8,('#40525c','#4a5e68','#384850')[f%3],-13,y+1.55,0,rough=.08)]+[bx(.35,3.1,.5,'#b9bcba',-8.5,y+1.5,z,rough=.85,tex='concrete') for z in(-5.7,-1.9,1.9,5.7)]
    P+=[bx(.9,34,.9,'#d9a514',-12,44,4.5,rough=.6),bx(.5,.5,26,'#d9a514',-12,62,-2,rough=.6),bx(9.2,1.4,12.2,'#c3c6c4',-13,57.3,0,rough=.9,tex='concrete')]; return join(P),w
if __name__=='__main__':
    from view import view; from PIL import Image; I=[]
    a,w,_=block(12.5,4,PAL[0],'chawl',1); b,w2,_=block(10,3,PAL[2],'shop',2); c,w3,_=block(15,5,'#e0c9b0','deco',3,trim='#b5553f'); print('tris',len(a['t']),len(b['t']),len(c['t'])); s=join(move(a,0,0,12.5),move(b,0,0,1.2),move(c,0,0,-11.4)); T,_=terminus(); M,_=market(); Q,_=mill(); print(len(T['t']),len(M['t']),len(Q['t']),len(tower()[0]['t']))
    def sh(o,res=(950,600),**q): view({'a':(o['v'],o['t'],o['c'])},'/tmp/a.png',res=res,spp=16,sun=(.8,1.1,-.6),**q); I.append(Image.open('/tmp/a.png').convert('RGB'))
    sh(s,d=(1,.35,.55),c=(0,8,0),size=36); sh(s,d=(1,.12,.7),c=(1,2.2,3),size=13); sh(T,d=(1,.25,.5),c=(0,13,0),size=56); sh(join(M,move(Q,0,0,34)),d=(1,.25,.5),c=(0,11,16),size=60)
    W=Image.new('RGB',(1900,1200)); [W.paste(i,(950*(k%2),600*(k//2))) for k,i in enumerate(I)]; W.save('h2.png')
