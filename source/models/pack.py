# Bakes soft shading, makes distant versions, and writes one gzipped file: [u32 header length][json][planes]
import pickle, json, gzip, struct, sys, time, os, numpy as np
from props import *; from mk_rider import chai, CZ; from bike import dabba; import cow as cowmod
from scipy.spatial import cKDTree
OUT={}; BLOB=[]; POS=0
def plane16(a): d=np.diff(a.astype(np.int64),prepend=0)&0xffff; return (d&255).astype(np.uint8).tobytes()+(d>>8).astype(np.uint8).tobytes()
def order(t,n): # number vertices in the order triangles use them, so indices compress
    f=t.ravel(); u,first=np.unique(f,return_index=True); o=u[np.argsort(first)]; m=np.full(n,-1); m[o]=np.arange(len(o)); return o,m[t]
def one_surface(p,T,J): # a triangle must lie on a single surface layer: give odd corners their own points
    m=np.round(p['m'][:,3]).astype(int); t=p['t'].copy(); a=m[t]; want=np.where(a[:,1]==a[:,2],a[:,1],a[:,0]); bad=np.argwhere(a!=want[:,None])
    if not len(bad): return p,T,J
    k,first,inv=np.unique(np.stack([t[bad[:,0],bad[:,1]],want[bad[:,0]]],1),axis=0,return_index=True,return_inverse=True); n=len(p['v']); t[bad[:,0],bad[:,1]]=n+inv.ravel(); src=k[:,0]; q={x:(np.concatenate([y,y[src]]) if x!='t' else t) for x,y in p.items()}; q['m'][n:,3]=k[:,1]; return q,np.concatenate([T,T[src]]),(None if J is None else np.concatenate([J,J[src]]))
def add(name,p,tint=None,morph=None,skin=None,walk=None,**meta):
    global POS
    p=dict(p); n=len(p['v']); T=np.zeros(n) if tint is None else tint; J=None
    if p['m'].shape[1]<4: p['m']=np.c_[p['m'],np.zeros(n)]
    if morph is None and skin is None and 'raw' not in p: p,T,J=one_surface(p,T,None if walk is None else walk[0]); n=len(p['v'])
    a=p.get('ao',np.ones(n)); o,t=order(p['t'],n); v=p['v'][o]; lo,hi=v.min(0),v.max(0); sc=np.maximum(hi-lo,1e-6); b=b''
    q=np.round((v-lo)/sc*65535).astype(np.int64)
    for k in range(3): b+=plane16(q[:,k])
    N=np.round(np.clip(p['n'][o],-1,1)*127).astype(np.int8); b+=b''.join(np.diff(N[:,k].astype(np.int16),prepend=0).astype(np.uint8).tobytes() for k in range(3))
    C=np.round(np.clip(np.c_[p['c'][o],a[o]],0,1)*255).astype(np.uint8); b+=b''.join(np.diff(C[:,k].astype(np.int16),prepend=0).astype(np.uint8).tobytes() for k in range(4))
    M4=p['m'][o]; Mt=np.round(np.clip(np.c_[M4[:,0],M4[:,1],M4[:,2]/1.25,(np.round(M4[:,3])+128*(T[o]>.5))/255],0,1)*255).astype(np.uint8) if 'raw' not in p else np.round(np.c_[p['raw'][o],np.zeros(n)]*255).astype(np.uint8); b+=b''.join(np.diff(Mt[:,k].astype(np.int16),prepend=0).astype(np.uint8).tobytes() for k in range(4))
    h=dict(n=len(o),i=int(t.size),lo=[round(float(x),5) for x in lo],sc=[round(float(x),6) for x in sc])
    if 'uv' in p: U=np.round(np.clip(p['uv'][o],0,1)*65535).astype(np.int64); b+=plane16(U[:,0])+plane16(U[:,1]); h['uv']=1
    if morph: # deltas from the base pose
        h['mo']=len(morph); D=np.stack([m['v'][o]-v for m in morph]); s=float(np.abs(D).max()); h['ms']=round(s,6)
        for k,m in enumerate(morph): e=np.round(D[k]/s*32767).astype(np.int64)&0xffff; b+=b''.join(plane16(e[:,j]) for j in range(3)); dn=np.round(np.clip((m['n'][o]-p['n'][o])/2,-1,1)*127).astype(np.int8); b+=b''.join(np.diff(dn[:,j].astype(np.int16),prepend=0).astype(np.uint8).tobytes() for j in range(3))
    if skin is not None: # two strongest bones
        W=skin[o]; i=np.argsort(-W,1)[:,:2]; w=np.take_along_axis(W,i,1); w/=w.sum(1,keepdims=True); b+=i[:,0].astype(np.uint8).tobytes()+i[:,1].astype(np.uint8).tobytes()+np.round(w[:,0]*255).astype(np.uint8).tobytes(); h['sk']=1
    if J is not None: b+=b''.join(np.diff(J[o][:,k].astype(np.int16),prepend=0).astype(np.uint8).tobytes() for k in range(4)); h['wk']=1; h['W']=walk[1]
    f=t.ravel().astype(np.int64); d=np.diff(f,prepend=0); z=np.where(d>=0,2*d,-2*d-1); b+=(z&255).astype(np.uint8).tobytes()+((z>>8)&255).astype(np.uint8).tobytes()+((z>>16)&255).astype(np.uint8).tobytes()
    h['o']=POS; h.update(meta); OUT[name]=h; BLOB.append(b); POS+=len(b); print(f'{name:10} {len(o):6} verts {t.shape[0]:6} tris  {len(b)//1024} KB',flush=True)
def lod(p,ratio,ang=60): # fewer triangles, but hems, cuffs and cap edges stay whole
    import pyfqmr; v=p['v']; w,inv=np.unique(np.round(v*5e4).astype(np.int64),axis=0,return_inverse=True); f=inv.ravel()[p['t']]; w=w/5e4; f=f[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2])]; q=pyfqmr.Simplify(); q.setMesh(w,f); q.simplify_mesh(target_count=int(len(f)*ratio),aggressiveness=5,preserve_border=True,verbose=False); w,f,_=q.getMesh(); w=np.asarray(w,float); f=np.asarray(f,int)
    i,n,tt=smoothn(w,f,ang); k=cKDTree(v).query(w[i])[1]; o=dict(v=w[i],n=n,t=tt,c=p['c'][k],m=p['m'][k])
    if 'ao' in p: o['ao']=p['ao'][k]
    return o
def lod_parts(p,ratio): # far version of a vehicle: each painted part on its own, so glass never bleeds into bodywork; nuts and trims go, flat panels stay
    import pyfqmr; t=p['t']; v=p['v']; key=np.unique(np.round(np.c_[p['c'],p['m'][:,:2]][t[:,0]]*24).astype(int),axis=0,return_inverse=True)[1].ravel(); out=[]
    for k in np.unique(key):
        T=t[key==k]; w,inv=np.unique(np.round(v[T].reshape(-1,3)*5e4).astype(np.int64),axis=0,return_inverse=True); f=inv.reshape(-1,3); w=w/5e4; f=f[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2])]
        if np.linalg.norm(np.ptp(w,axis=0))/2<.05 or not len(f): continue
        area=np.linalg.norm(np.cross(w[f[:,1]]-w[f[:,0]],w[f[:,2]]-w[f[:,0]]),axis=1).mean()/2
        if len(f)>90 and area<.004: q=pyfqmr.Simplify(); q.setMesh(w,f); q.simplify_mesh(target_count=max(40,int(len(f)*ratio)),aggressiveness=4,preserve_border=True,verbose=False); w,f,_=q.getMesh(); f=np.asarray(f,int); w=np.asarray(w,float)
        i,n,tt=smoothn(w,f,50); near_=cKDTree(v[np.unique(T)]).query(w[i])[1]; src=np.unique(T)[near_]; out.append(dict(v=w[i],n=n,t=tt,c=p['c'][src],m=p['m'][src],ao=p['ao'][src]))
    a=np.concatenate([o['ao'] for o in out]); q=join(*[{k:o[k] for k in 'vntcm'} for o in out]); q['ao']=a; return q
near=lambda c,k,e=.03:(np.abs(c-hexc(k)).max(1)<e).astype(float)
def pair(name,p,r,rays=28,dist=1.,tint=None,walk=None,parts=False,**meta): # near and far versions
    t0=tint if isinstance(tint,np.ndarray) else near(p['c'],tint) if tint else None; ao(p,rays,dist,**({'floor':meta.pop('floor')} if 'floor' in meta else {})); add(name,p,t0,walk=walk,**meta); q=(lod_parts if parts else lod)(p,r); add(name+'_',q,t0[cKDTree(p['v']).query(q['v'])[1]] if t0 is not None else None,walk=None if walk is None else (walk[0][cKDTree(p['v']).query(q['v'])[1]],walk[1]))
def held(n,p,g): # what people carry
    if n in('walk3','walk4'): return join(p,move(rbox(.072,.145,.011,.004,'#101114',1,rough=.15),g[0]-.01,g[1]+.03,g[2]-.005,(-.5,.2,0)),move(rbox(.062,.128,.002,.001,'#9fc4e8',1,rough=.1,glow=.5),g[0]-.008,g[1]+.034,g[2]+.004,(-.5,.2,0)))
    if n=='mate': return join(p,move(dabba('#e07a14'),g[0],g[1]+.015,g[2]-.03))
    if n=='walk1': # open umbrella
        a=np.linspace(0,2*np.pi,33); c=g+[-.02,.92,.10]; q=[rod(g-[0,.26,.0],c+[0,.10,0],.008,'#8c8f93',6,rough=.3,metal=.9),tube(bez(g-[0,.26,0],g-[0,.36,0],g+[.0,-.30,.09],n=7),.012,'#4a2f1c',7)]
        for i in range(8):
            t=a[4*i:4*i+5]; f=np.array([[[c[0]+R*np.sin(x)*(1-.05*np.sin((x-t[0])/(t[-1]-t[0])*np.pi)*(R>.3)),c[1]+.09-.30*(R/.58)**2.1,c[2]+R*np.cos(x)] for x in t] for R in(0.004,.2,.4,.58)]); q+=[grid(f,'#17181c',50,flip=False,rough=.45),grid(f-[0,.004,0],'#101114',50,flip=True,rough=.6)]
        return join(p,*q)
    return p
def bunting():
    P=[]; x=np.linspace(-9.6,9.6,45); y=6.55-.55*(1-(x/9.6)**2); P.append(tube(np.stack([x,y,0*x],1),.010,'#2a2a2a',4,caps=False)); C=['#c23a5a','#d8a21c','#2f6fb4','#2f8a5a','#d8682a','#e6e0d2']
    for i in range(36): k=(i+.5)/36*44; j=int(k); f=k-j; px=x[j]+(x[j+1]-x[j])*f; py=y[j]+(y[j+1]-y[j])*f; w=.05*np.sin(i*1.7); g=np.array([[[px-.19,py,0],[px+.19,py,0]],[[px-.10,py-.22,.03+w],[px+.10,py-.22,.03+w]],[[px-.004,py-.44,.02+w*2],[px+.004,py-.44,.02+w*2]]]); P+=[grid(g,C[i%6],80,flip=q,rough=.8) for q in(False,True)]
    return join(P)
DYE=dict(walk0='#8fb0cf',walk1='#d9cfb8',walk2='#b51f4e',walk3='#c9722b',walk4='#1f8a78',fan0='#eef0f2',fan1='#e0a21c',mate='#efece3') # the garment that differs from person to person
def cloth(p,rough=.86): # sewn things get the woven surface
    p=dict(p); m=p['m'] if p['m'].shape[1]>3 else np.c_[p['m'],np.zeros(len(p['m']))]; m=m.copy(); m[(m[:,0]>rough)&(m[:,1]<.3),3]=9; p['m']=m; return p
def body(p): # painted sheet metal on vehicles
    p=dict(p); m=(p['m'] if p['m'].shape[1]>3 else np.c_[p['m'],np.zeros(len(p['m']))]).copy(); m[(m[:,0]>.06)&(m[:,0]<.30)&(m[:,1]<.5)&(m[:,2]<.02),3]=11; p['m']=m; return p
def hide(p): # greying shoulders and hips, dusty legs, a few darker dapples
    p=dict(p); v=p['v']; w=p['c'].min(1)>.55; n=noise3(v,3.2,4,7); n2=noise3(v,14,3,9); y=v[:,1]; k=np.ones(len(v)); k*=1-.30*np.clip((n-.46)*4,0,1); k*=.90+.16*n2; leg=np.clip((.62-y)/.45,0,1); c=p['c'].copy(); c[w]=(c*k[:,None])[w]*(1-leg[w,None]*np.array([.20,.27,.36])*(.6+.6*n[w,None])); p['c']=np.clip(c,0,1); return p
def steel(p): p=dict(p); m=(p['m'] if p['m'].shape[1]>3 else np.c_[p['m'],np.zeros(len(p['m']))]).copy(); m[m[:,1]>.8,3]=12; p['m']=m; return p
if __name__=='__main__':
    t0=time.time(); WALK=pickle.load(open('walk.pkl','rb')); res,low,W6,J,fr,wh,cr,ctr,mouth=pickle.load(open('rider.pkl','rb')); from bike import cycle; fr,wh,cr=cycle(); res={k:cloth(v) for k,v in res.items()}; low=cloth(low); base=res['ride']; other=join(low,fr,move(wh,0,.345,-.70),move(wh,0,.345,.45)); ao(base,40,.45,False,other); q=dict(res['sip']); ao(q,40,.45,False,other); base['ao']=np.maximum(base['ao'],.9*q['ao']); add('upper',base,morph=[res['sip'],res['back'],res['fwd']])
    q=lod(base,.24,75); D,I=cKDTree(base['v']).query(q['v'],k=3); w=1/(D+1e-4); w/=w.sum(1,keepdims=True); mv=lambda m,k:((m[k]-base[k])[I]*w[...,None]).sum(1); add('upper_',q,morph=[dict(v=q['v']+mv(m,'v'),n=q['n']+mv(m,'n')) for m in(res['sip'],res['back'],res['fwd'])]); ao(low,36,.45,False,join(base,fr)); add('lower',low,skin=W6,J=J); q=lod(low,.30,75); add('lower_',q,skin=W6[cKDTree(low['v']).query(q['v'])[1]],J=J)
    ao(fr,24,.4,False); add('frame',fr); ao(wh,8,.2,False); add('wheel',wh); add('crank',cr); tea,gl=chai(); add('tea',tea); add('glass',gl); d=steel(dabba('#c22a1f')); tn=near(d['c'],'#c22a1f'); ao(d,24,.25,False); add('dabba',d,tn); q=lod_parts(d,.16); add('dabba_',q,near(q['c'],'#c22a1f'))
    pair('taxi',body(sedan('#101012',roof='#f0b400',taxi=True)),.09,parts=True); pair('hatch',body(hatch('#8f1d22')),.10,tint='#8f1d22',parts=True); pair('sedan',body(sedan('#8f1d22')),.09,tint='#8f1d22',parts=True); pair('bus',body(bus()),.12,dist=1.6,parts=True)
    c=cowmod.cow(); pair('cow',hide(c),.24)
    rv,_=pickle.load(open('p_rival.pkl','rb')); sc_=body(scooter('#138f86','#138f86')); rv=cloth(rv); m=near(rv['c'],'#ffffff',.14)*(rv['v'][:,1]>.62); q=join(rv,sc_); tn=np.r_[m,near(sc_['c'],'#138f86')]; ao(q,28,.7); add('rival',q,tn); l=lod(q,.32); add('rival_',l,tn[cKDTree(q['v']).query(l['v'])[1]])
    for n in('walk0','walk1','walk2','walk3','walk4','fan0','fan1','mate'): p,g=pickle.load(open(f'p_{n}.pkl','rb')); w,J_=WALK[n]; p=held(n,cloth(p,.69 if n=='walk2' else .86),np.array(g)); w=np.concatenate([w,np.zeros((len(p['v'])-len(w),4),np.uint8)]); k=hexc(DYE[n]); f=np.clip(p['c'].mean(1)/k.mean(),.84,1.16)[:,None]; dye=((np.linalg.norm(p['c']-k*f,axis=1)<.055)&(p['m'][:,3]==9)).astype(float); print(n,'cloth that can change colour',round(float(dye.mean()),2)); pair(n,p,.16,24,.6,tint=dye,walk=(w,J_))
    pair('scoot',body(scooter('#138f86')),.17,20,.6,tint='#138f86'); pair('cyc',join(fr,move(wh,0,.345,-.70),move(wh,0,.345,.45),move(cr,0,.30,CZ)),.15,12,.4)
    p,g=pickle.load(open('p_spit.pkl','rb')); p=cloth(p); k=(p['v'][p['t']][:,:,1].min(1)>.86); p['t']=p['t'][k]; ao(p,20,.5,False); add('spit',p); add('spit_',lod(p,.2))
    B=[('chawl0','chawl',11.2,3,0,dict(skin='old',roof='tile')),('chawl1','chawl',13.6,4,4,dict(skin='old')),('chawl2','chawl',12.2,5,7,dict(skin='plaster',roof='tile')),('shop0','shop',9.6,3,2,dict(skin='plaster',louvres=True)),('shop1','shop',12.2,4,1,dict(skin='old',louvres=True)),('shop2','shop',10.2,2,6,dict(skin='plaster',roof='tile')),('stone0','shop',13.0,4,None,dict(skin='stone',louvres=True))]
    for i,(n,st,w,fl,ci,kw) in enumerate(B): kw=dict(trim='#e2d6bf' if ci is not None else '#77573a',**kw); C_=PAL[ci] if ci is not None else '#ab8558'; a,w,H=block(w,fl,C_,st,i+3,**kw); by=block.bays; a=fine(a); ao(a,40,3.); add(n,a,w=round(w,2),bay=by); a,_,_=block(w,fl,C_,st,i+3,lo=True,**kw); ao(a,20,3.); add(n+'_',a)
    for i,(c_,tr,fl) in enumerate([('#e3c4b4','#b2503c',5),('#e8d29a','#2d7672',6),('#a9c9bf','#efe6d2',5)]): a,w,H=block(14.4,fl,c_,'deco',i+20,trim=tr); by=block.bays; a=fine(a); ao(a,40,3.); add(f'deco{i}',a,w=w,bay=by); a,_,_=block(14.4,fl,c_,'deco',i+20,trim=tr,lo=True); ao(a,20,3.); add(f'deco{i}_',a)
    for n,f in(('terminus',terminus),('market',market),('mill',mill),('tower',tower)): a,w=f(); a=fine(a,2.2); ao(a,28,4.); add(n,a,w=w)
    a,w=tower(lo=True); ao(a,20,4.); add('tower_',a)
    for n,f in(('tree',tree),('palm',palm)): a,l=f(); ao(a,10,1.); add(n,a); add(n+'L',l)
    for n,f in(('lamp',lamp),('pole',pole),('gantry',gantry),('bridge',bridge),('train',train),('pav',pav),('tray',tray),('bunting',bunting),('gola',lambda:join(ell(.13,.13,.20,'#8a0f0a',12,rough=.12),move(ell(.06,.06,.08,'#a5170e',8,rough=.12),.05,.04,.22)))): a=f(); ao(a,14,.8); add(n,a)
    pair('tapri',tapri(),.35,14,.8); pair('flowers',flowers(),.13,14,.8); pair('arch',arch(),.17,14,.8)
    a,w=seawall(); ao(a,16,1.); add('sea',a,w=w)
    j=json.dumps(OUT,separators=(',',':')).encode(); raw=struct.pack('<I',len(j))+j+b''.join(BLOB); z=gzip.compress(raw,9); json.dump({'about':'3D models for Tiffin Toofan, made for this game: rider, vehicles, animals, people and buildings. data = base64 of gzip of [header length][json header][delta-coded vertex and index planes]; unpack() in index.html reads it.','data':__import__('base64').b64encode(z).decode()},open('../../models.json','w'),separators=(',',':')); print('raw',len(raw)//1024,'KB  packed',len(z)//1024,'KB  tris',sum(h['i'] for h in OUT.values())//3,'in',round(time.time()-t0),'s')
