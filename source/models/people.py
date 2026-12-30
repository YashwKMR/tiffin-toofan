from mk_rider import *; import fast_simplification as fs, sys, time
def reduce(p,ratio,ang=70):
    v=p['v']; k,first,inv=np.unique(np.round(v*5e4).astype(np.int64),axis=0,return_index=True,return_inverse=True); inv=inv.ravel(); w=v[first]; t=inv[p['t']]; t=t[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,0]!=t[:,2])]; a,b=fs.simplify(w.astype(np.float32),t.astype(np.int32),1-ratio,agg=4); i=cKDTree(v).query(a)[1]; j,n,tt=smoothn(a.astype(float),b,ang); return dict(v=a[j].astype(float),n=n,t=tt,c=p['c'][i][j],m=p['m'][i][j])
def stand(h,kind,t=1.):
    A=dict(L=((-.24,.80,-.03),(-1,0,.55)),R=((.24,.80,-.03),(1,0,.55))); H={}; C=dict(L=22,R=22); L=dict(L=((-.10,.075,-.05),(0,0,-1)),R=((.115,.075,.045),(0,0,-1))); rot={'root':(-1,4,0),'spine03':(2,-4,0),'head':(-6,8,0)}
    if kind=='cheer': A=dict(L=((-.36,1.86,-.10),(-1,-.2,.2)),R=((.33,1.90,-.12),(1,-.2,.2))); H=dict(L=((-.15,1,-.1),(0,.1,-1)),R=((.15,1,-.1),(0,.1,-1))); C=dict(L=14,R=10); rot['head']=(8,0,0)
    if kind=='phone': A['R']=((.115,1.18,-.30),(1,-.7,.1)); H['R']=((-.35,.55,-.75),(-.5,.6,.5)); C['R']=48; rot['head']=(-24,-6,0)
    if kind=='brolly': A['R']=((.20,1.20,-.27),(1,-.8,.2)); H['R']=((-.45,.25,-.85),(-.9,0,.3)); C['R']=66
    if kind=='offer': A['R']=((.20,1.33,-.52),(1,-.5,0)); H['R']=((0,.12,-1),(0,1,.1)); C['R']=26; A['L']=((-.30,1.02,-.30),(-1,-.4,.3)); rot['head']=(0,10,0)
    if kind=='lean': A['R']=((.36,1.16,-.42),(1,-.6,.2)); H['R']=((0,-.5,-1),(0,-1,.2)); rot={'root':(-14,0,0),'head':(10,0,0)}
    if kind=='seat': rot={'root':(-6,0,0),'spine03':(-5,0,0),'neck01':(4,0,0),'head':(4,0,0)}; mv=np.array([0,.815,.30])-(h.head['upperleg01.L']+h.head['upperleg01.R'])/2; L=dict(L=((-.115,.435,-.16),(-.35,.7,-1)),R=((.115,.435,-.16),(.35,.7,-1))); A=dict(L=((-.335,1.075,-.245),(-1,-.6,.3)),R=((.335,1.075,-.245),(1,-.6,.3))); H=dict(L=((.12,-.2,-1),(0,-1,.1)),R=((-.12,-.2,-1),(0,-1,.1))); C=dict(L=62,R=62)
    else: mv=np.array([0,-.012,0])
    sc=h.v[np.unique(tris(F['body'])),1].max()/1.67; rot={b:np.multiply(r,t) for b,r in rot.items()}; h.pose(rot=rot,move=mv*t); kw=dict(arms={},legs={},hands=H if t>.999 else {},curl={s_:c*t for s_,c in C.items()})
    for sd in 'LR':
        w,f=h.at('wrist.'+sd),h.at('foot.'+sd); seat=kind=='seat'; kw['arms'][sd]=(w+(np.array(A[sd][0])*(1 if seat else sc)-w)*t,A[sd][1]); kw['legs'][sd]=(f+(np.array(L[sd][0])*(1 if seat else sc)-f)*t,L[sd][1])
    return h.pose(rot=rot,move=mv*t,**kw)
def hairdo(h,style,c):
    r=face_space(h,h.v); T=tris(F['body']); hm=skin_colour(r,EAR,style!='long')[1]; f=T[(hm[T].min(1)>.3)&(r[T][:,:,1].min(1)>1.40)]; i,j=np.unique(f,return_inverse=True); n=normals(r,T)[i]; vol={'short':.013,'long':.009,'thin':.004}[style]; e=np.clip((hm[i]-.3)/.6,0,1)*np.clip((r[i][:,1]-1.50)/.05,.25,1); v=r[i]+n*(e*vol*(.7+.6*noise3(r[i]*[1,.4,1],55,2,3)))[:,None]; t=j.reshape(-1,3); p=[part(v,t,normals(v,t),hexc(c)*(.75+.5*noise3(r[i]*[1,.15,1],260,2,4))[:,None],.42)]
    if style=='long': p+=[move(ell(.046,.042,.036,c,16,rough=.42),0,1.545,.085),move(disc(.0042,'#8c0f16',10,'z',.002,rough=.6),0,1.594,-.1475)]
    q=join(p); q['v']=face_space(h,q['v'],True); return q
def person(name,sex='male',look={},kind='stand',top='shirt',topc='#4a78a8',low='trousers',lowc='#2b2f3a',hair='short',hairc='#15110f',tone=(.575,.385,.27),beard=.3,tache=False,topi=False,lod=.35,frames=46,helmet=None):
    t0=time.time(); h=Human(sex=sex,**{**dict(height=1.67 if sex=='male' else 1.57,old=.12),**look}); fr=[h.v]+[stand(h,kind,max(.001,i/26)) for i in range(1,27)]; V=stand(h,kind); fr+=[V]*(frames-27); s_=h.v[np.unique(tris(F['body'])),1].max()/1.67; P=[]
    sleeve={'shirt':-.20,'full':.93,'tee':-.30,'kurta':.30,'kameez':-.10,'blouse':-1.0}[top]; hem={'shirt':.79,'full':.79,'tee':.80,'kurta':.52,'kameez':.50,'blouse':.99}[top]*s_
    class G_(Tunic): pass
    g=Tunic(h,sleeve=sleeve,hem=hem,neck=1.462*s_,waist=1.0*s_,sub=1 if name in('fan0',) else 0,flare=.10 if top not in('tee','shirt','full') else .03,loose=.013,sl_loose=.018,step=.035) if top!='blouse' else None
    leg=[f for f in quad('helper-tights') if h.v[f,1].mean()<1.0*s_ and h.v[f,1].min()>.075*s_]
    if low!='sari':
        ob=lambda p:(.010+.016*np.clip((.75*s_-p[:,1])/.4,0,1)) if low=='jeans' else .016+.034*np.clip((.80*s_-p[:,1])/.45,0,1); gp=Garment(h,leg,ob,lambda p:(p[:,1]>.93*s_).astype(float),sub=0); (py,)=drape(gp,fr,wind=.6,shrink=-.03,quality=5); py=smooth(py,gp.t,1); n=normals(py,gp.t); ry=gp.S@h.v[gp.idx]; py=py-n*(.012*SS(.76*s_,.88*s_,ry[:,1]))[:,None]; cc=hexc(lowc)*(1+(noise3(ry,24,3,2)[:,None]-.5)*(.5 if low=='jeans' else .14)); P.append(part(py,gp.t,normals(py,gp.t),cc,.9))
    else:
        q=quad('helper-skirt'); g2=Garment(h,q,lambda p:.012+0*p[:,1],lambda p:(p[:,1]>.93*s_).astype(float),sub=1); b=V[g2.idx]; p=g2.S@h.v[g2.idx]; ang=np.arctan2(p[:,0],-p[:,2]); n=normals(p,g2.t); dn=SS(.95*s_,.55*s_,p[:,1]); p=p+n*(dn*(.012*np.sin(ang*9)+.016*np.exp(-(ang/.35)**2)*np.sin(ang*42)))[:,None]; p[:,1]=np.maximum(p[:,1]-.05,.012); edge=SS(.10,.085,p[:,1]); P.append(part(p,g2.t,normals(p,g2.t),hexc(lowc)*(1-edge[:,None])+hexc('#d9a62a')*edge[:,None],.7))
        bl=[f for f in quad('helper-tights') if (h.v[f,1].mean()>1.06*s_ and h.v[f,1].mean()<1.43*s_ and np.abs(h.v[f,0]).mean()<.235)]; gb_=Garment(h,bl,lambda p:.006+0*p[:,1],lambda p:0*p[:,1],sub=0); vb=gb_.on(V); P.append(part(vb,gb_.t,normals(vb,gb_.t),hexc(topc),.8))
        from mathutils.bvhtree import BVHTree; from mathutils import Vector
        allv=np.concatenate([V,P[0]['v']]); T_=np.concatenate([tris(F['body']),P[0]['t']+len(V)]); bt=BVHTree.FromPolygons(allv.tolist(),T_.tolist()); path=bez((.17,.92,-.05),(.02,1.12,-.30),(-.10,1.30,-.22),(-.135,1.43,-.03),n=14); path=np.concatenate([path,bez((-.135,1.43,-.03),(-.13,1.42,.16),(-.10,1.15,.17),(-.08,.78,.20),n=16)[1:]])*s_; wd=np.concatenate([np.linspace(.16,.075,14),np.linspace(.075,.12,15)]); rows=[]
        for i,c in enumerate(path):
            tg=norm(path[min(i+1,len(path)-1)]-path[max(i-1,0)]); ctr=np.array([0,c[1],-.01]); out=norm(c-ctr); sd=norm(np.cross(tg,out)); row=[]
            for u in np.linspace(-1,1,9):
                q=c+sd*u*wd[i]; o=np.array([0,q[1],-.01]); d=norm(q-o); hit=bt.ray_cast(Vector(o+d*.6),Vector(-d),.6)[0]; rad=max(np.linalg.norm(np.array(hit)-o) if hit else 0,np.linalg.norm(q-o) if i>16 else 0); row.append(o+d*(rad+.021+.004*np.sin(u*14+i*.3)))
            rows.append(row)
        R=np.array(rows); R[1:-1]=(R[:-2]+R[2:]+2*R[1:-1])/4; cc=np.tile(hexc(lowc),(R.shape[0],R.shape[1],1)); cc[:,[0,-1]]=hexc('#d9a62a'); cc[-2:]=hexc('#d9a62a'); P+=[grid(R,cc,180,rough=.7),grid(R,cc,180,flip=True,rough=.7)]
    if g:
        (gv,)=drape(g,[fatten(h,v,.014) for v in fr],wind=.4,shrink=-.03,quality=5,bend=.4); gv=smooth(gv,g.t,1); rest=g.on(h.v); sh=Shirt(g.q,g.q0,rest,c=topc,cuff=.0035 if top!='kurta' else .006,collar=top in('shirt','full','kurta'),placket=top in('shirt','full','kurta') and s_>.97,pocket=top in('shirt','full') and s_>.97,trim='#d9a62a' if top=='kameez' else None); P.append(sh.p(gv,rough=.88))
    s,_=skin(h,V,lambda c:(c[1]>1.33*s_ and abs(c[0])<.21) or abs(c[0])>(.215 if sleeve<.2 else .30 if sleeve<.6 else .40) or c[1]<.12 or (low=='sari' and c[1]>.9 and abs(c[0])<.3),tone=tone,beard=beard,brow=1 if sex=='male' else .7,kohl=0 if sex=='male' else .8,lip=(.47,.27,.23) if sex=='male' else (.55,.18,.17),hair=hairc,burn=sex=='male'); P.append(s)
    k=h if s_>.985 else Human(**RIDER); hd=head_bits(k,topi=topi,tache=tache,hair=hairc); hd['v']=hd['v'] if s_>.985 else face_space(h,face_space(k,hd['v']),True)
    hd['keep']=1; P.append({**rigid(hd,h,'head'),'keep':1})
    if not topi and not helmet: P.append(rigid(hairdo(h,hair,hairc),h,'head'))
    if helmet:
        c=np.array([0,1.592,-.028])*[1,1,1]; a=np.linspace(0,2*np.pi,28,endpoint=False); prof=[(-.105,.80),(-.09,.93),(-.03,1.0),(.03,.98),(.075,.80),(.105,.45),(.112,.0)]; H=grid(np.array([[[.118*r_*np.sin(x),y+(.055*max(0,-np.cos(x))**2 if y<-.05 else 0),.138*r_*np.cos(x)] for x in a] for y,r_ in prof]),helmet,60,wrap=True,flip=True,rough=.12); vis=grid(np.array([[[.121*r_*np.sin(x),y,.141*r_*np.cos(x)] for x in np.linspace(np.pi-1.05,np.pi+1.05,14)] for y,r_ in((-.035,.995),(.0,.995),(.035,.965))]),'#0b0d10',60,flip=True,rough=.05); P.append(rigid(move(join(H,vis),*c),h,'head'))
    for i,sd in enumerate('LR'): # shoes
        b=np.unique(tris(F['body'])); w=WM[b][:,[BN.index(x) for x in BN if (x.startswith('foot') or x.startswith('toe')) and x.endswith(sd)]].sum(1)>.5; ft=h.v[b][w]; H_=ft[ConvexHull(ft[:,[0,2]]).vertices][:,[0,2]]; c=H_.mean(0); a=np.linspace(0,2*np.pi,20,endpoint=False); R=hull_r(H_,c,a); rg=lambda s2,y,dz=0:np.stack([c[0]+R*s2*np.cos(a),np.full(20,y),c[1]+dz+R*s2*np.sin(a)],1)
        shoe=join(grid(np.array([rg(.9,-.010),rg(1.05,-.008),rg(1.05,.010)]),'#cfcac0' if low=='jeans' else '#15110e',40,wrap=True,rough=.8),grid(np.array([rg(1.03,.010),rg(1.0,.035),rg(.80,.062,.02),rg(.42,.085,.045),rg(.3,.10,.05)]),'#d9d6ce' if low=='jeans' else '#1c1613',60,wrap=True,rough=.5)); P.append(rigid(shoe,h,'foot.'+sd))
    out=[]
    for q in P: nt=len(q['t']); out.append(reduce(q,min(1,lod*(1 if nt<4000 else .55))) if nt>500 and 'keep' not in q else {k:q[k] for k in 'vntcm'})
    p=join(out); grip=np.mean([h.at('finger3-1.R'),h.at('finger3-2.R'),h.at('finger3-3.R',True),h.at('finger1-3.R',True)],0); print(name,'tris',len(p['t']),'grip',np.round(grip,3),round(time.time()-t0),'s',flush=True); return p,grip
CAST=dict(
 rival=dict(kind='seat',top='tee',topc='#ffffff',low='jeans',lowc='#2a3a5c',helmet='#17181b',lod=.5,look=dict(old=.02)),
 walk0=dict(kind='stand',top='shirt',topc='#8fb0cf',lowc='#2c2a2b',tache=True,look=dict(old=.35,shape={'averagemuscle-maxweight':.45,'averagemuscle-averageweight':.55})),
 walk1=dict(kind='brolly',top='kurta',topc='#d9cfb8',low='trousers',lowc='#e6e1d6',hair='thin',hairc='#8c8883',beard=.1,look=dict(old=.8,shape={'averagemuscle-minweight':.6,'averagemuscle-averageweight':.4})),
 walk2=dict(sex='female',kind='stand',top='blouse',topc='#7a1230',low='sari',lowc='#b51f4e',hair='long',beard=0,look=dict(old=.22,shape={'averagemuscle-averageweight':.8,'averagemuscle-maxweight':.2})),
 walk3=dict(kind='phone',top='tee',topc='#c9722b',low='jeans',lowc='#31405f',tone=(.52,.335,.23),beard=.5,look=dict(old=.02,race=dict(caucasian=.5,african=.3,asian=.2))),
 walk4=dict(sex='female',kind='phone',top='kameez',topc='#1f8a78',lowc='#e8dcc0',hair='long',beard=0,look=dict(old=.03)),
 fan0=dict(kind='cheer',top='shirt',topc='#eef0f2',lowc='#23262e',tache=False,beard=.35,lod=.5,look=dict(old=.1)),
 fan1=dict(sex='female',kind='cheer',top='kameez',topc='#e0a21c',lowc='#8f1d3a',hair='long',beard=0,lod=.5,look=dict(old=.08)),
 mate=dict(kind='offer',top='kurta',topc='#efece3',lowc='#e8e4da',topi=True,tache=True,lod=.5,look=dict(old=.5,race=dict(caucasian=.6,african=.24,asian=.16),shape={'averagemuscle-averageweight':1.0})),
 spit=dict(kind='lean',top='shirt',topc='#b9a2d8',lowc='#333',tache=True,beard=.7,lod=.5,look=dict(old=.4,shape={'averagemuscle-maxweight':.5,'averagemuscle-averageweight':.5})))
if __name__=='__main__':
    for n in (sys.argv[1:] or CAST): 
        try: pickle.dump(person(n,**CAST[n]),open(f'p_{n}.pkl','wb'))
        except Exception as e: import traceback; print(n,'FAILED'); traceback.print_exc()
