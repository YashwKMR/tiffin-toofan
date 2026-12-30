# Tailoring: cut garments from the body's clothing shells and drape them with Blender's cloth solver while the body moves into its pose.
import bpy, numpy as np, struct, os, scipy.sparse as sp
from human import *
def catmull(q,n): # one Catmull-Clark step on quads as a sparse matrix, keeps open edges open
    q=np.asarray(q); m=len(q); E={}; fe=[]; ef=[]
    for f in q:
        r=[]
        for a,b in zip(f,np.roll(f,-1)):
            k=(min(a,b),max(a,b)); i=E.setdefault(k,len(E)); 
            if i==len(ef): ef.append([])
            ef[i].append(len(fe)); r.append(i)
        fe.append(r)
    ed=np.array(list(E)); ne=len(ed); R=[];C=[];D_=[]
    add=lambda r,c,d:(R.append(r),C.append(c),D_.append(d))
    for i,f in enumerate(q): [add(n+ne+i,a,.25) for a in f]
    inner=np.array([len(x)==2 for x in ef])
    for i,(a,b) in enumerate(ed):
        if inner[i]: add(n+i,a,.25);add(n+i,b,.25);[add(n+i,c,.125*.5) for fi in ef[i] for c in q[fi]]; 
        else: add(n+i,a,.5);add(n+i,b,.5)
    nb=[[] for _ in range(n)]; nf=[[] for _ in range(n)]; bd=[[] for _ in range(n)]
    for i,(a,b) in enumerate(ed): nb[a].append(b); nb[b].append(a); (None if inner[i] else (bd[a].append(b),bd[b].append(a)))
    for i,f in enumerate(q): [nf[a].append(i) for a in f]
    for v in range(n):
        if bd[v]: add(v,v,.75); [add(v,b,.25/len(bd[v])) for b in bd[v]]
        elif nb[v]:
            k=len(nb[v]); add(v,v,(k-3)/k+1/k); [add(v,b,1/k/k) for b in nb[v]]; [add(v,c,1/k/k/4) for fi in nf[v] for c in q[fi]]
        else: add(v,v,1)
    Q=np.array([[f[j],n+fe[i][j],n+ne+i,n+fe[i][j-1]] for i,f in enumerate(q) for j in range(4)]); return sp.csr_matrix((D_,(R,C)),(n+ne+m,n)),Q
def normals(v,t): 
    n=np.zeros_like(v); f=np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]); [np.add.at(n,t[:,i],f) for i in range(3)]; return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)
class Garment:
    """faces: quads on the full body mesh; off(rest verts)->offset in metres; pin(rest verts)->0..1"""
    def __init__(s,h,faces,off,pin,sub=1):
        q=np.array(faces); s.idx,i=np.unique(q,return_inverse=True); s.q0=i.reshape(-1,4); s.rest=h.v[s.idx]; s.off=off(s.rest)[:,None]; s.S=sp.identity(len(s.idx),format='csr'); s.q=s.q0
        for _ in range(sub): A,s.q=catmull(s.q,s.S.shape[0]); s.S=A@s.S
        s.pin=s.S@pin(s.rest); s.t0=tris(s.q0.tolist()); s.t=np.concatenate([s.q[:,:3],s.q[:,[0,2,3]]]); s.w=s.S@WM[s.idx]
    def on(s,v): p=v[s.idx]; return s.S@(p+normals(p,s.t0)*s.off)
gb=lambda p:np.stack([p[:,0],-p[:,2],p[:,1]],1); bg=lambda p:np.stack([p[:,0],p[:,2],-p[:,1]],1)
def pc2(f,frames): 
    a=np.stack([gb(x) for x in frames]).astype('<f4')
    with open(f,'wb') as o: o.write(b'POINTCACHE2\0'+struct.pack('<iiffi',1,a.shape[1],1.,1.,a.shape[0])); o.write(a.tobytes())
def drape(g,body,extra=(),want=None,shrink=-.03,wind=2.,stiff=12,bend=.25,quality=7,mass=.18,layers=()):
    """body: list of full posed vertex arrays, one per frame. extra: list of (list of verts per frame, tris). returns garment vertices at the wanted frames."""
    bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; n=len(body); sc.frame_start=1; sc.frame_end=n; sc.gravity=(0,-wind,-9.8)
    T=tris(F['body']); u,i=np.unique(T,return_inverse=True)
    def mk(name,frames,t,col=True):
        m=bpy.data.meshes.new(name); m.from_pydata(gb(frames[0]).tolist(),[],np.asarray(t).tolist()); o=bpy.data.objects.new(name,m); bpy.context.collection.objects.link(o); f=f'/tmp/{name}.pc2'; pc2(f,frames); c=o.modifiers.new('c','MESH_CACHE'); c.cache_format='PC2'; c.filepath=f; c.frame_start=1; c.interpolation='LINEAR'
        if col: o.modifiers.new('k','COLLISION'); o.collision.thickness_outer=.006; o.collision.thickness_inner=.12; o.collision.cloth_friction=12; o.collision.use_culling=False
        return o
    mk('body',[b[u] for b in body],i.reshape(-1,3))
    for k,(fr,t) in enumerate(list(extra)+list(layers)): mk(f'x{k}',fr,t)
    o=mk('cloth',[g.on(b) for b in body],g.q,False); vg=o.vertex_groups.new(name='pin'); [vg.add([i],float(p),'REPLACE') for i,p in enumerate(g.pin) if p>.001]
    c=o.modifiers.new('cloth','CLOTH'); s=c.settings; s.quality=quality; s.mass=mass; s.tension_stiffness=s.compression_stiffness=stiff; s.shear_stiffness=stiff*.4; s.bending_stiffness=bend; s.tension_damping=s.compression_damping=6; s.air_damping=2; s.vertex_group_mass='pin'; s.pin_stiffness=1; s.shrink_min=shrink; c.collision_settings.collision_quality=3; c.collision_settings.distance_min=.006; c.collision_settings.use_self_collision=False; c.point_cache.frame_start=1; c.point_cache.frame_end=n
    out={}; want=want or [n]
    for f in range(1,n+1):
        sc.frame_set(f)
        if f in want: e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()); m=e.to_mesh(); a=np.zeros(len(m.vertices)*3); m.vertices.foreach_get('co',a); out[f]=bg(a.reshape(-1,3)); e.to_mesh_clear()
    return [out[f] for f in want]
quad=lambda k:[f for f in F[k] if len(f)==4]
class Tunic(Garment):
    """A shirt or kurta: the shell's torso and sleeves, with the open bottom edge extended down to a hem."""
    def __init__(s,h,sleeve=.33,hem=.60,flare=.10,loose=.016,sl_loose=.02,waist=1.0,step=.03,sub=1,neck=1.44):
        v=h.v; bone=np.array(BN)[WM.argmax(1)]; el,wr=h.head['lowerarm01.L'],h.head['wrist.L']; keep=[]
        for f in quad('helper-tights'):
            c=v[f].mean(0); arm=any(bone[i][:8] in('lowerarm','upperarm') or bone[i].startswith(('wrist','meta','finger')) for i in f) and abs(c[0])>.17
            if arm: m=c*[-np.sign(c[0]),1,1]; m[0]=-abs(c[0]); keep+=[f] if (m-el)@(wr-el)/((wr-el)@(wr-el))<sleeve else []
            elif c[1]>waist and c[1]<neck+.35*abs(c[0]): keep.append(f)
        q=np.array(keep); s.idx,i=np.unique(q,return_inverse=True); q=i.reshape(-1,4); rest=v[s.idx]
        cnt={}
        for f in q:
            for a,b in zip(f,np.roll(f,-1)): cnt[(a,b)]=1
        open_=[(a,b) for a,b in cnt if (b,a) not in cnt]; nxt={a:b for a,b in open_ if max(rest[a,1],rest[b,1])<waist+.06 and abs(rest[a,0])<.2}
        a=next(iter(nxt)); loop=[a]
        while nxt.get(loop[-1],a)!=a: loop.append(nxt[loop[-1]])
        s.n0=len(rest); body=v[np.unique(tris(F['body']))]; body=body[np.abs(body[:,0])<.26]; c0=rest[loop].mean(0); P=[rest]; Q=[q]; prev=np.array(loop); y=waist-.02; k=len(rest); r0=rest[loop]-c0
        while y>hem:
            dr=r0*[1,0,1]; dr/=np.linalg.norm(dr,axis=1,keepdims=True); near=body[np.abs(body[:,1]-y)<.035]; sup=((near-c0)@dr.T).max(0); r=np.maximum(np.linalg.norm(r0*[1,0,1],axis=1)+(waist-y)*flare,sup+.022); r=(r+np.roll(r,1)+np.roll(r,-1))/3; ring=c0+dr*r[:,None]; ring[:,1]=y; P.append(ring); now=np.arange(k,k+len(loop)); k+=len(loop); Q.append(np.stack([prev,now,np.roll(now,-1),np.roll(prev,-1)],1)); prev=now; y-=step
        s.r=np.concatenate(P); q=np.concatenate(Q); far=np.abs(rest[:,0])>.2; s.off=np.where(far,sl_loose,loose)[:,None]; s.q0=q; s.t0=tris(q.tolist()); s.S=sp.identity(len(s.r),format='csr'); s.q=q
        for _ in range(sub): A,s.q=catmull(s.q,s.S.shape[0]); s.S=A@s.S
        pin=np.zeros(len(s.r)); pin[:s.n0]=np.clip((rest[:,1]-1.40)/.03,0,1)*(np.abs(rest[:,0])<.1); s.pin=s.S@pin; s.t=np.concatenate([s.q[:,:3],s.q[:,[0,2,3]]]); s.r0=s.r.copy()
    def on(s,v): p=s.r0.copy(); p[:s.n0]=v[s.idx]; n=normals(p,s.t0); p[:s.n0]+=n[:s.n0]*s.off; return s.S@p
def boxmesh(c,sz): 
    p=np.array([[x,y,z] for x in(-.5,.5) for y in(-.5,.5) for z in(-.5,.5)])*sz+c; return p,np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
def fatten(h,v,a=.02): # stand-in for the trousers underneath
    t=tris(F['body']); n=normals(v,t); m=np.clip((1.0-h.v[:,1])/.06,0,1)*np.clip((h.v[:,1]-.1)/.05,0,1); return v+n*(m*a)[:,None]
def smooth(v,t,k=1,a=.5):
    e=np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]); e=np.unique(np.sort(e,1),axis=0); n=len(v); A=sp.coo_matrix((np.ones(2*len(e)),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),(n,n)).tocsr(); d=np.maximum(A.sum(1).A1 if hasattr(A.sum(1),'A1') else np.asarray(A.sum(1)).ravel(),1)
    for _ in range(k): v=v*(1-a)+(A@v)/d[:,None]*a
    return v
