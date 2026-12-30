# Human bodies from the CC0 MakeHuman base mesh. Output is in game space: metres, y up, facing -z, the person's left is -x.
import numpy as np, json, os, urllib.request
from scipy.spatial.transform import Rotation as Ro
D='makehuman/'; RAW='https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/targets/'
V=[];VT=[];F={};FT={};cur=None
for l in open(D+'base.obj'):
    p=l.split()
    if not p: continue
    if p[0]=='v': V.append([float(x) for x in p[1:4]])
    elif p[0]=='vt': VT.append([float(x) for x in p[1:3]])
    elif p[0]=='g': cur=p[1]; F.setdefault(cur,[]); FT.setdefault(cur,[])
    elif p[0]=='f': q=[x.split('/') for x in p[1:]]; F[cur].append([int(x[0])-1 for x in q]); FT[cur].append([int(x[1])-1 for x in q])
BASE=np.array(V); UV=np.array(VT)
SK=json.load(open(D+'default.mhskel')); W=json.load(open(D+'weights.mhw'))['weights']
FILES={os.path.basename(l.strip()):l.strip().split('data/targets/')[1] for l in open('makehuman/files.txt') if l.strip().endswith('.target') and 'data/targets/' in l}
def target(name):
    f=D+'targets/'+name+'.target'; os.makedirs(D+'targets',exist_ok=True)
    if not os.path.exists(f): urllib.request.urlretrieve(RAW+FILES[name+'.target'],f)
    a=np.array([l.split() for l in open(f) if l.strip() and l[0]!='#'],float); d=np.zeros_like(BASE)
    if len(a): d[a[:,0].astype(int)]=a[:,1:4]
    return d
BN=[]; # bones in parent-first order
while len(BN)<len(SK['bones']): BN+=[b for b,v in SK['bones'].items() if b not in BN and (v['parent'] is None or v['parent'] in BN)]
WM=np.zeros((len(BASE),len(BN)),np.float32)
for b,l in W.items():
    if b in BN: a=np.array(l); WM[a[:,0].astype(int),BN.index(b)]=a[:,1]
WM/=np.maximum(WM.sum(1,keepdims=True),1e-6)
norm=lambda v:v/np.linalg.norm(v)
def between(a,b): # shortest rotation taking a to b
    a,b=norm(a),norm(b); c=np.cross(a,b); s=np.linalg.norm(c); return Ro.from_rotvec(c/s*np.arctan2(s,a@b)) if s>1e-8 else Ro.identity()
class Human:
    def __init__(s,sex='male',race=dict(caucasian=.62,african=.2,asian=.18),old=.25,shape=None,height=1.68,**extra):
        v=BASE.copy()
        for r,w in race.items():
            for age,a in (('young',1-old),('old',old)): v+=target(f'{r}-{sex}-{age}')*w*a
        for t,w in (shape or {'averagemuscle-averageweight':1}).items(): v+=target(f'universal-{sex}-young-{t}')*w
        for t,w in extra.items(): v+=target(t.replace('_','-'))*w
        v=v*.1*[-1,1,-1]; body=np.unique(np.concatenate([np.array(f) for f in F['body']])); lo=v[body,1].min(); v[:,1]-=lo; v*=height/v[body,1].max(); s.v=v
        J={k:v[i].mean(0) for k,i in SK['joints'].items()}; s.head={b:J[SK['bones'][b]['head']] for b in BN}; s.tail={b:J[SK['bones'][b]['tail']] for b in BN}
        s.axis={}; s.palm={}
        for sd in 'LR': f0=norm(s.head['finger3-1.'+sd]-s.head['wrist.'+sd]); s.palm[sd]=norm(np.cross(f0,s.head['finger2-1.'+sd]-s.head['finger5-1.'+sd]))*(1 if sd=='L' else -1); s.axis[sd]=np.cross(f0,s.palm[sd])
    def pose(s,rot={},move=(0,0,0),arms={},legs={},hands={},curl={}):
        """rot: bone -> rotation vector in degrees (game axes, on top of its parent). arms/legs: side -> (target, pole). hands: side -> (finger dir, palm normal)."""
        G={}
        def world(b,p): R,t=G[b]; return R.apply(p)+t
        def setb(b,R): h=world(P[b],s.head[b]) if P[b] else s.head[b]+move; G[b]=(R,h-R.apply(s.head[b]))
        P={b:SK['bones'][b]['parent'] for b in BN}; ik={}
        for side,(a,l) in {**{'a'+k:v for k,v in arms.items()}}.items(): ik['upperarm01.'+side[1]]=('upperarm01','lowerarm01','wrist',a,l,side[1])
        for side,(a,l) in {**{'l'+k:v for k,v in legs.items()}}.items(): ik['upperleg01.'+side[1]]=('upperleg01','lowerleg01','foot',a,l,side[1])
        done={}
        for b in BN:
            p=P[b]; Rp=G[p][0] if p else Ro.identity(); R=Rp
            if b in ik:
                u,m,e,tg,pole,sd=ik[b]; A,M,E=(s.head[x+'.'+sd] for x in (u,m,e)); H=world(p,A); L1,L2=np.linalg.norm(M-A),np.linalg.norm(E-M); d=np.asarray(tg,float)-H; D_=min(np.linalg.norm(d),(L1+L2)*.998); n=norm(d)
                c=(L1*L1+D_*D_-L2*L2)/(2*L1*D_); q=np.asarray(pole,float); q=norm(q-n*(q@n)); K=H+n*L1*c+q*L1*np.sqrt(max(0,1-c*c)); T_=H+n*D_
                R1=between(Rp.apply(M-A),K-H)*Rp; R2=between(R1.apply(E-M),T_-K)*R1; done[u+'.'+sd]=done[u[:-1]+'2.'+sd]=R1; done[m+'.'+sd]=done[m[:-1]+'2.'+sd]=R2
            if b in done: R=done[b]
            side=b[-1]
            if b.startswith('wrist') and side in hands:
                fd,pn=(np.asarray(x,float) for x in hands[side]); f0=norm(s.head['finger3-1.'+side]-s.head[b]); n0=s.palm[side]
                A0=np.stack([f0,n0,np.cross(f0,n0)],1); fd=norm(fd); pn=norm(pn-fd*(pn@fd)); A1=np.stack([fd,pn,np.cross(fd,pn)],1); R=Ro.from_matrix(A1@A0.T)
            if b.startswith('finger') and side in curl:
                k=int(b[6]); j=int(b[8]); a=curl[side]*({1:.35}.get(k,1))*{1:.9,2:1.15,3:.8}[j]; ax=s.axis[side]; R=Rp*Ro.from_rotvec(ax*np.radians(a)) if k>1 else Rp*Ro.from_rotvec(ax*np.radians(a))
            if b in rot: R=Ro.from_rotvec(np.radians(rot[b]))*R
            setb(b,R)
        s.G=G; M=np.stack([np.concatenate([G[b][0].as_matrix(),G[b][1][:,None]],1) for b in BN]); return np.einsum('vb,bij,vj->vi',WM,M,np.c_[s.v,np.ones(len(s.v))])
    def at(s,b,tail=False): R,t=s.G[b]; return R.apply((s.tail if tail else s.head)[b])+t
EAR=(lambda m:np.clip(m/m.max()*2.2-.35,0,1))(np.linalg.norm(target('l-ear-scale-incr'),axis=1)+np.linalg.norm(target('r-ear-scale-incr'),axis=1))
def tris(faces): return np.array([t for f in faces for t in ([f[:3],[f[0],f[2],f[3]]] if len(f)==4 else [f])])
# the rider: slim, in his forties, strong nose, a little age around the eyes and cheeks
RIDER=dict(old=.34,height=1.67,shape={'averagemuscle-averageweight':.45,'averagemuscle-minweight':.55},race=dict(caucasian=.66,african=.2,asian=.14),l_eye_height2_incr=.45,r_eye_height2_incr=.45,mouth_angles_up=.55,mouth_scale_horiz_incr=.15)
LEAN=20; SIPT=np.array([-.040,1.412,-.292])
def riding(h,arm='ride',crank=None,t=1.):
    """t: 0 standing to 1 on the cycle, for the cloth to follow."""
    lean=LEAN*t; hip=np.array([0,.955,.20]); rot={'root':(-lean,0,0),'spine04':(-5*t,0,0),'spine02':(-6*t,0,0),'spine01':(-5*t,0,0),'neck01':(9*t,0,0),'neck02':(9*t,0,0),'head':(12*t,0,0)}
    mv=(hip-(h.head['upperleg01.L']+h.head['upperleg01.R'])/2)*t; R=Ro.from_rotvec(np.radians([-lean,0,0])); c=h.head['root']; mid=(h.head['upperleg01.L']+h.head['upperleg01.R'])/2; mv=mv-t*(R.apply(mid-c)+c-mid)
    kw=dict(rot=rot,move=mv,arms={},legs={},hands={},curl={})
    if t>0:
        h.pose(rot=rot,move=mv)
        for sd,sg in (('L',-1),('R',1)):
            rest_w,rest_f=h.at('wrist.'+sd),h.at('foot.'+sd); a=1 if crank is None else None
            grip=np.array([sg*.265,1.095,-.205]); pole=np.array([sg*.55,-1,.25]); fd=np.array([-sg*.22,-.22,-1.]); pn=np.array([0,-1,.15]); cu=62
            if sd=='R' and arm=='sip': grip=np.array([.098,1.395,-.315]); pole=np.array([1,-.75,.15]); fd=np.array([-.80,.25,-.50]); pn=np.array([-.40,.10,.9]); cu=50
            if sd=='R' and arm=='back': grip=np.array([.42,1.62,.16]); pole=np.array([1,-.25,.5]); fd=np.array([.1,1,.25]); pn=np.array([0,-.2,-1]); cu=40
            if sd=='R' and arm=='fwd': grip=np.array([.27,1.42,-.55]); pole=np.array([.8,-.6,0]); fd=np.array([0,-.05,-1]); pn=np.array([0,-1,0]); cu=8
            kw['arms'][sd]=(rest_w+(grip-rest_w)*t,pole); kw['hands'][sd]=(fd,pn); kw['curl'][sd]=cu*t
            foot=np.array([sg*.105,.385,.055]); kw['legs'][sd]=(rest_f+(foot-rest_f)*t,np.array([sg*.16,.25,-1]))
        if t<.999:
            kw['hands']={}
        for sd in 'LR': rot['foot.'+sd]=(8*t,0,0)
        if arm=='sip':
            rot['head']=(16,0,0); h.pose(**kw); b0,e0=h.at('finger1-1.R'),h.at('finger1-3.R',True); q=between(e0-b0,SIPT-b0); rot['finger1-1.R']=tuple(np.degrees(q.as_rotvec())) # thumb wraps the glass
    return h.pose(**kw)
if __name__=='__main__':
    h=Human(**RIDER); print('height',h.v[np.unique(tris(F['body'])),1].max()); [print(b,np.round(h.head[b],3)) for b in ('root','upperleg01.L','lowerleg01.L','foot.L','upperarm01.L','lowerarm01.L','wrist.L','head','finger3-1.L')]
    import bpy
    def show(vs,name,x):
        T=tris(F['body']+F['helper-l-eye']+F['helper-r-eye']); u,i=np.unique(T,return_inverse=True); m=bpy.data.meshes.new(name); p=vs[u]*[1,-1,1]; m.from_pydata([(a+x,b,c) for a,b,c in np.stack([vs[u][:,0],-vs[u][:,2],vs[u][:,1]],1)],[],i.reshape(-1,3).tolist()); m.shade_smooth(); o=bpy.data.objects.new(name,m); bpy.context.collection.objects.link(o)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for i,a in enumerate(('stand','ride','sip','back','fwd')): show(h.v if a=='stand' else riding(h,a),a,i*1.05)
    sc=bpy.context.scene; sc.render.engine='CYCLES'; sc.cycles.samples=8; sc.cycles.use_denoising=False; w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.6,.7,.8,1)
    s=bpy.data.lights.new('s','SUN'); s.energy=3; so=bpy.data.objects.new('s',s); so.rotation_euler=(.8,.3,.6); bpy.context.collection.objects.link(so)
    c=bpy.data.cameras.new('c'); c.type='ORTHO'; c.ortho_scale=5.6; co=bpy.data.objects.new('c',c); bpy.context.collection.objects.link(co); sc.camera=co
    import mathutils
    d=mathutils.Vector((-.75,.95,.25)); co.location=mathutils.Vector((2.1,-.0,.95))+d*8; co.rotation_euler=d.to_track_quat('Z','Y').to_euler(); sc.render.resolution_x=1500; sc.render.resolution_y=560; sc.render.filepath='h.png'; bpy.ops.render.render(write_still=True)
