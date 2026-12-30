# Small modelling kit. A part is a dict of arrays: v positions, n normals, t triangles, c colour (sRGB 0..1), m (rough, metal, glow).
import numpy as np
from scipy.spatial.transform import Rotation as Ro
rng=np.random.default_rng(3)
def hexc(h):
    if not isinstance(h,str): return np.asarray(h,float)
    h=h if len(h)==7 else '#'+''.join(x*2 for x in h[1:]); return np.array([int(h[i:i+2],16)/255 for i in(1,3,5)])
TEX=dict(plain=0,plaster=1,old=2,brick=3,stone=4,concrete=5,wood=6,shutter=7,tile=8,cloth=9,tarp=10,paint=11,steel=12,bark=13) # surface layers, see surf.py
def part(v,t,n,c,rough=.6,metal=0.,glow=0.,tex=0):
    v=np.asarray(v,float); c=hexc(c); return dict(v=v,t=np.asarray(t,int).reshape(-1,3),n=np.asarray(n,float),c=np.broadcast_to(c,(len(v),3)).copy() if c.ndim==1 else c,m=np.tile([rough,metal,glow,TEX.get(tex,tex)],(len(v),1)).astype(float))
def join(*ps):
    ps=[q for p in ps for q in (p if isinstance(p,(list,tuple)) else [p])]; o=0; T=[]
    for p in ps: T.append(p['t']+o); o+=len(p['v'])
    four=lambda m:m if m.shape[1]>3 else np.c_[m,np.zeros(len(m))]
    return dict(v=np.concatenate([p['v'] for p in ps]),n=np.concatenate([p['n'] for p in ps]),c=np.concatenate([p['c'] for p in ps]),m=np.concatenate([four(p['m']) for p in ps]),t=np.concatenate(T))
def move(p,x=0,y=0,z=0,rot=None,s=1.,mirror=False):
    q={k:a.copy() for k,a in p.items()}; s=np.broadcast_to(np.asarray(s,float),3); q['v']=q['v']*s; q['n']=q['n']/s; q['n']/=np.maximum(np.linalg.norm(q['n'],axis=1,keepdims=True),1e-9)
    if mirror: q['v'][:,0]*=-1; q['n'][:,0]*=-1; q['t']=q['t'][:,::-1].copy()
    if rot is not None: R=Ro.from_euler('xyz',rot); q['v']=R.apply(q['v']); q['n']=R.apply(q['n'])
    q['v']=q['v']+[x,y,z]; return q
both=lambda p:[p,move(p,mirror=True)]
def smoothn(v,t,ang=40): # split normals where faces meet at more than ang degrees
    f=np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]); a=np.linalg.norm(f,axis=1,keepdims=True); u=f/np.maximum(a,1e-12); key=np.unique(np.round(v*2e4).astype(np.int64),axis=0,return_inverse=True)[1].ravel(); ci=t.ravel(); fi=np.repeat(np.arange(len(t)),3); k=key[ci]; o=np.argsort(k,kind='stable'); st=np.r_[0,np.flatnonzero(np.diff(k[o]))+1,len(o)]; N=np.zeros((len(ci),3)); cs=np.cos(np.radians(ang))
    for a0,b0 in zip(st[:-1],st[1:]): i=o[a0:b0]; g=fi[i]; w=(u[g]@u[g].T>cs); N[i]=w@f[g]
    N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-12); q=np.round(np.c_[v[ci]*2e4,N*200]).astype(np.int64); _,first,inv=np.unique(np.c_[q,ci],axis=0,return_index=True,return_inverse=True); return ci[first],N[first],inv.reshape(-1,3)
def surf(v,t,c,ang=40,**k): 
    v=np.asarray(v,float); t=np.asarray(t,int); i,n,t2=smoothn(v,t,ang); c=hexc(c); return part(v[i],t2,n,c[i] if c.ndim==2 else c,**k)
def rbox(w,h,d,r=.02,c='#888888',seg=1,**k):
    H=np.array([w,h,d])/2; r=min(r,H.min()*.98); I=H-r; ph=r*np.tan(np.linspace(0,np.pi/4,seg+1)); V=[];N=[];T=[]
    for ax in range(3):
        a,b=(ax+1)%3,(ax+2)%3; A=np.r_[-I[a]-ph[::-1],I[a]+ph]; B=np.r_[-I[b]-ph[::-1],I[b]+ph]
        for sg in(-1,1):
            g=np.zeros((len(A),len(B),3)); g[...,a]=A[:,None]; g[...,b]=B[None]; g[...,ax]=sg*H[ax]; p=g.reshape(-1,3); q=np.clip(p,-I,I); n=p-q; n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9); o=sum(map(len,V)); V.append(q+n*r); N.append(n); m=len(B)
            for i in range(len(A)-1):
                for j in range(m-1): s=o+i*m+j; f=[[s,s+m,s+m+1],[s,s+m+1,s+1]]; T+=f if sg>0 else [x[::-1] for x in f]
    return part(np.concatenate(V),T,np.concatenate(N),c,**k)
def grid(P,c,ang=50,wrap=False,flip=False,**k): # surface through an (i,j) lattice of points
    P=np.asarray(P,float); a,b=P.shape[:2]; I,J=np.meshgrid(np.arange(a-1),np.arange(b if wrap else b-1),indexing='ij'); J2=(J+1)%b; s=lambda i,j:(i*b+j).ravel(); t=np.concatenate([np.stack([s(I,J),s(I+1,J),s(I+1,J2)],1),np.stack([s(I,J),s(I+1,J2),s(I,J2)],1)]); t=t[:,::-1] if flip else t; v=P.reshape(-1,3); area=np.linalg.norm(np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]),axis=1); t=t[area>1e-10]; c=np.asarray(c) if not isinstance(c,str) else c; return surf(v,t,c.reshape(-1,3) if not isinstance(c,str) and c.ndim==3 else c,ang,**k)
def lathe(prof,c,n=20,ang=35,**k): # prof: list of (r,y) from bottom to top
    th=np.linspace(0,2*np.pi,n,endpoint=False); P=np.array([[[r*np.cos(a),y,r*np.sin(a)] for a in th] for r,y in prof]); return grid(P,c,ang,wrap=True,flip=False,**k)
def tube(path,r,c,n=8,caps=True,ang=50,**k):
    P=np.asarray(path,float); r=np.broadcast_to(np.asarray(r,float),len(P)); T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True); u=np.cross(T[0],[0,1,0] if abs(T[0][1])<.9 else [1,0,0]); u/=np.linalg.norm(u); R=[]
    for i in range(len(P)): u=u-T[i]*(u@T[i]); u/=np.linalg.norm(u); w=np.cross(T[i],u); a=np.linspace(0,2*np.pi,n,endpoint=False); R.append(P[i]+r[i]*(np.cos(a)[:,None]*u+np.sin(a)[:,None]*w))
    if caps: R=[np.repeat(P[:1],n,0)]+R+[np.repeat(P[-1:],n,0)]
    return grid(np.array(R),c,ang,wrap=True,flip=True,**k)
rod=lambda a,b,r,c,n=8,**k:tube([a,b],r,c,n,**k)
def bez(*p,n=12): t=np.linspace(0,1,n)[:,None]; p=[np.asarray(x,float) for x in p]; return (1-t)**2*p[0]+2*t*(1-t)*p[1]+t*t*p[2] if len(p)==3 else (1-t)**3*p[0]+3*t*(1-t)**2*p[1]+3*t*t*(1-t)*p[2]+t**3*p[3]
def ring(R,r,c,n=40,m=8,axis='x',**k):
    a=np.linspace(0,2*np.pi,n,endpoint=False); b=np.linspace(0,2*np.pi,m,endpoint=False); P=np.array([[[r*np.sin(y),(R+r*np.cos(y))*np.cos(x),(R+r*np.cos(y))*np.sin(x)] for y in b] for x in a]+[[[r*np.sin(y),R+r*np.cos(y),0] for y in b]]); p=grid(P,c,60,wrap=True,**k); return p if axis=='x' else move(p,rot=(0,np.pi/2,0) if axis=='z' else (0,0,np.pi/2))
def ell(rx,ry,rz,c,n=14,e=1.,ang=70,**k): # superellipsoid, e<1 is boxier
    f=lambda x:np.sign(x)*np.abs(x)**e; th=np.linspace(0,2*np.pi,n,endpoint=False); ph=np.linspace(-np.pi/2,np.pi/2,max(5,n//2+1)); P=np.array([[[rx*f(np.cos(p))*f(np.cos(a)),ry*f(np.sin(p)),rz*f(np.cos(p))*f(np.sin(a))] for a in th] for p in ph]); return grid(P,c,ang,wrap=True,**k)
def disc(r,c,n=20,axis='x',thick=.01,**k): p=lathe([(0,-thick/2),(r*.97,-thick/2),(r,-thick/2+.002),(r,thick/2-.002),(r*.97,thick/2),(0,thick/2)],c,n,**k); return move(p,rot={'x':(0,0,-np.pi/2),'y':None,'z':(np.pi/2,0,0)}[axis])
def ao(p,rays=40,dist=1.,ground=True,extra=None,floor=.0):
    from mathutils.bvhtree import BVHTree; from mathutils import Vector
    V=p['v'];T=p['t']; 
    if extra is not None: T=np.concatenate([T,extra['t']+len(V)]); V=np.concatenate([V,extra['v']])
    b=BVHTree.FromPolygons(V.tolist(),T.tolist()); i=np.arange(rays)+.5; r=np.sqrt(i/rays); a=np.pi*(1+5**.5)*i; L=np.stack([r*np.cos(a),r*np.sin(a),np.sqrt(1-r*r)],1); out=np.ones(len(p['v']))
    for k,(o,n) in enumerate(zip(p['v'],p['n'])):
        u=np.cross(n,[0,1,0] if abs(n[1])<.9 else [1,0,0]); u/=np.linalg.norm(u)+1e-9; D=L[:,:1]*u+L[:,1:2]*np.cross(n,u)+L[:,2:]*n; O=Vector(o+n*.004); h=0
        for d in D:
            q=b.ray_cast(O,Vector(d),dist)[3]
            if q is not None: h+=1-(q/dist)**.5*.6
            elif ground and d[1]<-.02 and (o[1]-floor)/-d[1]<dist*1.6: h+=.45
        out[k]=1-h/rays
    p['ao']=out; return p
def paint(p,f): p['c']=np.clip(f(p['v'],p['c'],p['n']),0,1); return p
def noise3(v,scale=1.,oct=3,seed=0): # cheap value noise
    r=np.random.default_rng(seed); G=r.random((32,32,32)); out=0; a=1; s=0
    for _ in range(oct):
        q=np.asarray(v)*scale; i=np.floor(q).astype(int); f=q-i; f=f*f*(3-2*f); o=0
        for d in np.ndindex(2,2,2): j=(i+d)%32; w=np.prod(np.where(np.array(d)==1,f,1-f),axis=1); o=o+G[j[:,0],j[:,1],j[:,2]]*w
        out=out+a*o; s+=a; a*=.5; scale*=2.03
    return out/s

def fine(p,L=1.6,rounds=5,area=.5,ids=(1,2,3,4,5,14)): # split big wall faces so soft shading has somewhere to live
    p={k:a.copy() for k,a in p.items()}
    for _ in range(rounds):
        v,t=p['v'],p['t']; big=(np.linalg.norm(np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]),axis=1)*.5>area)&np.isin(np.round(p['m'][t[:,0],3]),ids); keep=t[~big]; t=t[big]
        if not len(t): break
        E=np.sort(np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),axis=1); u,inv=np.unique(E,axis=0,return_inverse=True); inv=inv.ravel(); ln=np.linalg.norm(v[u[:,0]]-v[u[:,1]],axis=1); cut=ln>L
        if not cut.any(): break
        mid=np.full(len(u),-1); mid[cut]=len(v)+np.arange(cut.sum()); a,b=u[cut].T
        for k in list(p):
            if k!='t': p[k]=np.concatenate([p[k],(p[k][a]+p[k][b])/2])
        n=p['n']; p['n']=n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9); m=mid[inv].reshape(3,-1).T; out=[]
        for (i,j,k),(x,y,z) in zip(t,m): # x between i-j, y between j-k, z between k-i
            c=(x>=0)+(y>=0)+(z>=0)
            if c==0: out.append((i,j,k)); continue
            if c==3: out+=[(i,x,z),(x,j,y),(z,y,k),(x,y,z)]; continue
            while not(x>=0 and (c==1 or z<0)): i,j,k,x,y,z=j,k,i,y,z,x
            out+=[(i,x,k),(x,j,k)] if c==1 else [(x,j,y),(i,x,y),(i,y,k)]
        p['t']=np.concatenate([np.array(out,int).reshape(-1,3),keep])
    return p
