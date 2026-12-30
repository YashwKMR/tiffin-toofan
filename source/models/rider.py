from dress import *; import kit as K; from kit import *
from scipy.spatial import cKDTree
SS=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1)); mixc=lambda a,b,w:a*(1-w[:,None])+hexc(b)*w[:,None]
WHITE='#f3f2ed'
def skin_colour(p,ear=None,burn=True,tone=(.575,.385,.27),beard=.4,brow=1.,lip=(.47,.27,.23),hair='#15110f',grey=.25,kohl=0.,cap=True):
    """Paint a face on rest-pose points, in the coordinates of a 1.67 m person (see face_space)."""
    x,y,z=np.abs(p[:,0]),p[:,1],p[:,2]; c=np.tile(np.array(tone,float),(len(p),1)); nz=noise3(p,60,3,1)-.5; c*=1+nz[:,None]*.13; face=SS(-.06,-.10,z)*SS(1.44,1.47,y)
    c+=np.outer(face*np.exp(-((x-.038)**2/.0004+(y-1.53)**2/.0004)),(.045,-.005,-.012)); c+=np.outer(np.exp(-(x**2/.00012+(y-1.524)**2/.00015))*face,(.05,.0,-.01))
    eye=np.exp(-((x-.028)**2/.0003+(y-1.5625)**2/.00016))*face; c*=1-.36*eye[:,None]; fold=np.exp(-((x-.024-(1.525-y)*.55)**2/.00001))*SS(1.525,1.52,y)*SS(1.495,1.505,y)*face; c*=1-.2*fold[:,None]
    bd=face*SS(1.518,1.508,y)*SS(1.44,1.47,y)+SS(1.545,1.52,y)*SS(-.03,-.06,z)*SS(1.45,1.48,y)*(x>.05); c=mixc(c,(.30,.25,.225),np.clip(bd,0,1)*beard*(.75+nz*1.6))
    lw=SS(.0275,.022,x); up=SS(1.5115,1.5085,y+x*.12)*SS(1.4985,1.5005,y); lo=SS(1.4865,1.4905,y-x*.10)*SS(1.5005,1.4985,y); c=mixc(c,lip,np.clip((up+lo)*lw*face,0,1)*.85); c*=1-.45*(np.exp(-((y-1.4998)**2/.0000015))*lw*face)[:,None]
    by=1.5835+.006*np.sin(np.clip((x-.012)/.046,0,1)*np.pi*.8); br=SS(.0055,.002,np.abs(y-by))*SS(.009,.014,x)*SS(.06,.052,x)*face; c=mixc(c,hair,br*brow*.9); c*=1-kohl*.6*(np.exp(-((x-.028)**2/.00022+(y-1.5645)**2/.00003))*face)[:,None]
    yl=np.interp(z,[-.16,-.105,-.072,-.060,-.046,-.026,-.010,.1],[1.632,1.626,1.600,1.548 if burn else 1.580,1.574,1.545,1.506,1.494]); hm=SS(-.004,.006,y-yl+nz*.022)*(1 if ear is None else 1-ear); hc=mixc(np.tile(hexc(hair),(len(p),1)),(.42,.40,.38),np.clip(grey*SS(1.61,1.54,y)*(.6+nz*2),0,1)); return c*(1-hm[:,None])+hc*(1-.35*nz[:,None])*hm[:,None],hm
EYE=np.array([0,1.5646,-.1206])
def face_space(h,p,back=False): # line a face up with the 1.67 m reference by its eyes
    c=np.mean([h.v[np.unique(tris(F['helper-%s-eye'%e]))].mean(0) for e in 'lr'],0); k=1.67/h.v[np.unique(tris(F['body'])),1].max(); return (p-EYE)/k+c if back else (p-c)*k+EYE
class Follow: # small trims that ride on a draped garment
    def __init__(s,pts,gv,gt,off): 
        from mathutils.bvhtree import BVHTree; from mathutils import Vector
        b=BVHTree.FromPolygons(gv.tolist(),gt.tolist()); s.f=[];s.b=[]; s.off=np.asarray(off)[:,None]; s.gt=gt
        for q in pts: 
            l,n,f,_=b.find_nearest(Vector(q)); a,bb,c=gv[gt[f]]; M=np.stack([a,bb,c],1); w=np.linalg.lstsq(np.r_[M,np.ones((1,3))],np.r_[np.array(l),1],rcond=None)[0]; s.f.append(f); s.b.append(w)
        s.f=np.array(s.f); s.b=np.array(s.b)
    def at(s,gv): n=normals(gv,s.gt); t=s.gt[s.f]; return (gv[t]*s.b[:,:,None]).sum(1)+norm_(((n[t]*s.b[:,:,None]).sum(1)))*s.off
norm_=lambda a:a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-9)
def open_loops(q):
    e={(int(a),int(b)) for f in q for a,b in zip(f,np.roll(f,-1))}; n={a:b for a,b in e if (b,a) not in e}; L=[]
    while n:
        a=next(iter(n)); l=[a]; b=n.pop(a)
        while b!=a and b in n: l.append(b); b=n.pop(b)
        L.append(l)
    return L
def band(loop,gv,up,r,c,n=6,**k): # a rolled edge around an open loop
    P=smooth_loop(gv[loop],2); T=norm_(np.roll(P,-1,0)-np.roll(P,1,0)); ctr=P.mean(0); O=norm_(P-ctr-T*((P-ctr)*T).sum(1,keepdims=True)); U=np.cross(T,O); a=np.linspace(0,2*np.pi,n,endpoint=False); G=np.array([[p+up*u+r*(np.cos(x)*o+np.sin(x)*u*1.5) for x in a] for p,o,u in zip(P,O,U)]); G=np.concatenate([G,G[:1]]); return grid(G,c,80,wrap=True,**k)
def smooth_loop(p,k): 
    for _ in range(k): p=(np.roll(p,1,0)+np.roll(p,-1,0)+2*p)/4
    return p
def head_bits(h,topi=True,tache=True,hair='#15110f'):
    """Rigid parts that move with the head, in the rest pose."""
    from mathutils.bvhtree import BVHTree; from mathutils import Vector
    r=h.v; T=tris(F['body']); b=BVHTree.FromPolygons(r.tolist(),T.tolist()); out=[]
    for sg in(-1,1):
        e=ell(.0137,.0137,.0137,'#dcd3c8',26,rough=.12); c=np.array([sg*.0282,1.5646,-.1206]); g=norm_(np.array([[sg*-.03,-.05,-1.]]))[0]; a=np.arccos(np.clip(e['n']@g,-1,1)); col=e['c']*(1-.25*SS(.7,1.2,a))[:,None]; col=mixc(col,'#2e1b10',SS(.47,.42,a)); col=mixc(col,'#130b07',SS(.40,.45,a)*SS(.5,.44,a)); col=mixc(col,'#040303',SS(.2,.16,a)); e['c']=col; out.append(move(e,*c))
    if tache:
        xs=np.linspace(-.039,.039,31); P=[]
        for x in xs:
            u=abs(x)/.039; hgt=.0098*(1-u**2.6)+.0011; y=1.5118-.006*np.exp(-(x/.004)**2)*0-.0075*u**1.6+.0045*max(0,u-.8)*5; hit=b.ray_cast(Vector((x,y,-.3)),Vector((0,0,1)))[0]; z0=hit[2] if hit else -.13; d=.0065*(1-u**2)+.0018; P.append([[x,y+hgt*.5*np.cos(t)*1.05-(.0016 if abs(x)<.003 else 0),z0+.002-d*max(0,np.sin(t))*(1+.12*np.sin(x*2600))] for t in np.linspace(0,np.pi,9)])
        m=grid(P,hair,80,flip=False,rough=.55); m['c']=m['c']*(1+.5*(noise3(m['v']*[9,1,1],160,2,4)-.5))[:,None]+.02; m['c']=mixc(m['c'],(.40,.38,.36),np.clip(noise3(m['v']*[6,1,1],200,2,8)-.62,0,1)*1.6); out.append(m)
    if topi:
        s=r[np.unique(T)]; s=s[(np.abs(s[:,1]-1.607)<.006)]; ax=np.abs(s[:,0]).max()+.0065; z0,z1=s[:,2].min()-.0065,s[:,2].max()+.0065; cz=(z0+z1)/2; bz=(z1-z0)/2; th=np.linspace(0,2*np.pi,56,endpoint=False); rows=[(0,.985,.985),(-.001,1.01,1.01),(.03,1.03,1.025),(.060,1.035,1.03),(.0635,1.02,1.02),(.0632,.985,.99),(.076,.86,.99),(.093,.50,.99),(.1005,.22,.992),(.0985,.10,.99),(.090,.015,.985)]; P=[]
        for dy,sx,sz in rows:
            q=[]
            for a in th: pk=abs(np.cos(a))**5; tilt=-(np.cos(a)*bz)*.07; q.append([ax*sx*np.sin(a),1.603+dy*(1+.13*pk)+tilt,cz+bz*sz*np.cos(a)*(1+.03*pk*(dy>.03))])
            P.append(q)
        t=grid(np.array(P),WHITE,34,wrap=True,flip=True,rough=.92); n=noise3(t['v']*[1,1.6,1],38,3,5)-.5; t['v']=t['v']+t['n']*(n*.005)[:,None]; i,nn,tt=smoothn(t['v'],t['t'],38); t=dict(v=t['v'][i],n=nn,t=tt,c=t['c'][i],m=t['m'][i]); t['c']*=(1-.10*np.clip(n[i]*2,-1,1))[:,None]; out.append(t)
    return join(out)
def rigid(p,h,bone): R,t=h.G[bone]; q=dict(p); q['v']=R.apply(p['v'])+t; q['n']=R.apply(p['n']); return q
def skin(h,v,keep,**kw): # visible body faces only, painted in the rest pose
    f=[q for q in F['body'] if keep(h.v[q].mean(0))]; T=tris(f); u,i=np.unique(T,return_inverse=True); n=normals(v,tris(F['body']))[u]; c,hm=skin_colour(face_space(h,h.v[u]),EAR[u],**kw); p=part(v[u],i.reshape(-1,3),n,c,.52); p['m'][:,0]=.52+hm*.25; p['v']=p['v']+n*(hm*.004)[:,None]; return p,u

def hull_r(H,c,a): # distance from c to the edge of a convex outline in each direction
    e=np.roll(H,-1,0)-H; n=np.stack([e[:,1],-e[:,0]],1); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-12; d=(n*(H-c)).sum(1); n=n*np.sign(d)[:,None]; d=np.abs(d); D=np.stack([np.cos(a),np.sin(a)],1)@n.T; return np.where(D>1e-6,d/np.maximum(D,1e-6),9).min(1)
