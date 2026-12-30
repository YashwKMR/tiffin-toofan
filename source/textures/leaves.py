# Leaf sprays and a palm frond, modelled leaf by leaf and rendered flat: colour + transparency, and relief.
import bpy, numpy as np, cv2, os
O='../../'
def leaf(L,W,fold,droop,pointy,n=9): # midrib along +x from the stem, face up (+z)
    u=np.linspace(0,1,n); w=W*np.sin(np.pi*u**pointy)**.85; w[0]=w[-1]=.0006; z=-droop*L*u**2; V=[]; T=[]
    for i in range(n): V+=[(u[i]*L,-w[i],z[i]+fold*w[i]),(u[i]*L,0,z[i]),(u[i]*L,w[i],z[i]+fold*w[i])]
    for i in range(n-1):
        for k in(0,1): a=i*3+k; T+=[(a,a+3,a+4),(a,a+4,a+1)]
    return np.array(V),np.array(T),np.repeat(u,3),np.tile([-1.,0,1.],n)
def rot(ax,a): c,s=np.cos(a),np.sin(a); x,y,z=ax/np.linalg.norm(ax); return np.array([[c+x*x*(1-c),x*y*(1-c)-z*s,x*z*(1-c)+y*s],[y*x*(1-c)+z*s,c+y*y*(1-c),y*z*(1-c)-x*s],[z*x*(1-c)-y*s,z*y*(1-c)+x*s,c+z*z*(1-c)]])
def stick(P,r0,r1,m=5):
    P=np.asarray(P,float); n=len(P); V=[];T=[]
    for i,p in enumerate(P):
        t=P[min(i+1,n-1)]-P[max(i-1,0)]; t/=np.linalg.norm(t); u=np.cross(t,[0,0,1.]); u/=np.linalg.norm(u)+1e-9; w=np.cross(t,u); r=r0+(r1-r0)*i/(n-1)
        V+=[p+r*(np.cos(a)*u+np.sin(a)*w) for a in np.arange(m)*2*np.pi/m]
    for i in range(n-1):
        for k in range(m): a=i*m+k; b=i*m+(k+1)%m; T+=[(a,b,b+m),(a,b+m,a+m)]
    return np.array(V),np.array(T)
class Mesh:
    def __init__(s): s.V=[];s.T=[];s.C=[];s.o=0
    def add(s,V,T,C): s.V.append(V); s.T.append(T+s.o); s.C.append(np.broadcast_to(C,(len(V),3))); s.o+=len(V)
def spray(seed,kind): # boughs fanning out from the middle, twigs forking off them, leaves along every one
    r=np.random.default_rng(seed); M=Mesh(); big=kind=='long'; W=[]; t=np.linspace(0,1,9); nb=9 if big else 10
    def twig(o,a,R,z0,bend): d=np.array([np.cos(a),np.sin(a),0]); side=np.array([-d[1],d[0],0]); P=np.array([o+d*R*q+side*bend*R*np.sin(q*np.pi*.8)+np.array([0,0,z0+.05*q-.12*q*q]) for q in t]); P[:,:2]*=np.minimum(1,.44/np.maximum(np.linalg.norm(P[:,:2],axis=1),1e-6))[:,None]; return P
    for b in range(nb):
        a=b*2*np.pi/nb+r.uniform(-.22,.22); P=twig(np.zeros(3),a,r.uniform(.33,.44),r.uniform(-.03,.05),r.uniform(-.18,.18)); W.append((P,.06))
        for q,sd in((2,1),(3,-1),(5,1),(6,-1)): W.append((twig(P[q]*[1,1,0],a+sd*r.uniform(.55,1.0),r.uniform(.13,.21)*(1.15-.06*q),P[q][2]+r.uniform(-.05,.03),r.uniform(-.2,.2)),.18))
    for P,q0 in W:
        V,T=stick(P,.0038 if q0<.1 else .0024,.0011); M.add(V,T,(.26,.20,.11)); young=r.random()<.20; ln=np.linalg.norm(P[-1]-P[0]); m=max(4,int(ln/(.030 if big else .0175)))
        for i in range(m):
            q=q0+(1.02-q0)*i/(m-1); k=min(q,1)*8; j=min(int(k),7); p=P[j]+(P[j+1]-P[j])*(k-j); tg=P[j+1]-P[j]; tg=tg/(np.linalg.norm(tg)+1e-9); sd=1 if i%2 else -1; sp=r.uniform(.55,1.05)*(1.-.55*q); up=np.array([0,0,1.])+r.normal(0,.30,3); fw=tg*np.cos(sp)+np.cross([0,0,1.],tg)*np.sin(sp)*sd; fw+=np.array([0,0,r.uniform(-.38,.16)]); fw/=np.linalg.norm(fw); up-=fw*(up@fw); up/=np.linalg.norm(up); L=(r.uniform(.090,.130) if big else r.uniform(.052,.076))*(1.05-.25*q); V,T,u,v=leaf(L,L*(.150 if big else .31),r.uniform(.25,.60),r.uniform(.05,.38),1.05 if big else .92); B=np.stack([fw,np.cross(up,fw),up],1); V=p+V@B.T
            g=np.array([.115,.245,.040])*r.uniform(.62,1.22)*np.array([r.uniform(.80,1.30),1,r.uniform(.7,1.3)])
            if young: g=g*np.array([1.7,1.42,1.05])
            if r.random()<.02: g=np.array([.42,.34,.05])
            C=g*(1+.55*np.exp(-(v/.12)**2)[:,None]*(1-.6*u[:,None]))*(1.08-.22*u[:,None]); M.add(V,T,C)
    return M
def frond(): # one palm leaf seen flat: width 1/4 of its length
    r=np.random.default_rng(9); M=Mesh(); H=1.; P=np.array([[0.004*np.sin(q*5),-.5+q*.985,0.012*np.sin(q*3)] for q in np.linspace(0,1,14)]); V,T=stick(P,.0085,.0016,6); M.add(V,T,(.38,.40,.12))
    for i in range(74):
        q=(i+.7)/75
        for s in(-1,1):
            y=-.5+q*.97; L=.150*np.sin(np.pi*(.10+.84*q))**.55*r.uniform(.88,1.05); an=r.uniform(.62,.90)*(1-.30*q); fw=np.array([s*np.cos(an)*.98,np.sin(an)*.9,r.uniform(-.20,.10)]); fw/=np.linalg.norm(fw); up=np.array([s*.30,.15,1.])+r.normal(0,.16,3); up-=fw*(up@fw); up/=np.linalg.norm(up); V,T,u,v=leaf(L,.0068,.8,r.uniform(.10,.42),.72,8); B=np.stack([fw,np.cross(up,fw),up],1); V=np.array([0,y,.004])+V@B.T; V[:,0]=np.clip(V[:,0],-.1245,.1245); g=np.array([.150,.270,.055])*r.uniform(.70,1.22); M.add(V,T,g*(1-.25*u[:,None])+np.array([.20,.15,.03])*(u[:,None]**6))
    return M
def shoot(M,w,h,ox,name): # flat colour with a little self-shadow, then relief
    bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; sc.render.engine='CYCLES'; sc.cycles.samples=48; sc.cycles.use_denoising=False; sc.render.film_transparent=True; sc.render.resolution_x=w; sc.render.resolution_y=h; sc.view_settings.view_transform='Raw'; sc.render.image_settings.file_format='PNG'; sc.render.image_settings.color_mode='RGBA'; sc.render.image_settings.color_depth='16'; sc.cycles.pixel_filter_type='GAUSSIAN'; sc.cycles.filter_width=1.2
    V=np.concatenate(M.V); T=np.concatenate(M.T); C=np.concatenate(M.C); me=bpy.data.meshes.new('m'); me.from_pydata(V.tolist(),[],T.tolist()); me.polygons.foreach_set('use_smooth',[True]*len(T)); at=me.color_attributes.new('c','FLOAT_COLOR','POINT'); at.data.foreach_set('color',np.c_[C,np.ones(len(C))].ravel()); ob=bpy.data.objects.new('m',me); sc.collection.objects.link(ob); mt=bpy.data.materials.new('m'); mt.use_nodes=True; nt=mt.node_tree; nt.nodes.clear(); N=nt.nodes.new; out=N('ShaderNodeOutputMaterial'); em=N('ShaderNodeEmission'); nt.links.new(em.outputs[0],out.inputs[0]); me.materials.append(mt)
    cam=bpy.data.cameras.new('c'); cam.type='ORTHO'; cam.ortho_scale=1.; co=bpy.data.objects.new('c',cam); co.location=(0,0,3); sc.collection.objects.link(co); sc.camera=co
    col=N('ShaderNodeVertexColor'); col.layer_name='c'; ao=N('ShaderNodeAmbientOcclusion'); ao.inputs['Distance'].default_value=.10; ao.samples=6; mx=N('ShaderNodeMix'); mx.data_type='RGBA'; mx.blend_type='MULTIPLY'; mx.inputs['Factor'].default_value=.80; nt.links.new(col.outputs[0],mx.inputs[6]); nt.links.new(ao.outputs['AO'],mx.inputs[7]); nt.links.new(mx.outputs[2],em.inputs[0]); sc.render.filepath=f'/tmp/{name}_c.png'; bpy.ops.render.render(write_still=True)
    ge=N('ShaderNodeNewGeometry'); fl=N('ShaderNodeVectorMath'); fl.operation='MULTIPLY_ADD'; fl.inputs[1].default_value=(.5,.5,.5); fl.inputs[2].default_value=(.5,.5,.5); nt.links.new(ge.outputs['Normal'],fl.inputs[0]); nt.links.new(fl.outputs[0],em.inputs[0]); sc.cycles.samples=16; sc.render.filepath=f'/tmp/{name}_n.png'; bpy.ops.render.render(write_still=True)
    return [cv2.imread(f'/tmp/{name}_{k}.png',cv2.IMREAD_UNCHANGED).astype(np.float32)/65535 for k in'cn']
def spread(im,a): # push colour outwards under the transparent parts so edges don't darken when shrunk
    c=im.copy(); w=a.copy();
    for s in(1,2,4,8,16,40): b=cv2.GaussianBlur(np.dstack([im*a[...,None],a]),(0,0),s); f=b[...,:3]/np.maximum(b[...,3:],1e-5); k=np.clip(w*4,0,1)[...,None]; c=c*k+f*(1-k); w=np.maximum(w,np.clip(b[...,3]*3,0,1))
    return c
if __name__=='__main__':
    A=np.zeros((1024,768,4),np.float32); N=np.zeros((1024,768,3),np.float32); N[:]=(1,.5,.5)
    for M,(y,x,h,w),n in((spray(3,'long'),(0,0,512,512),'a'),(spray(5,'oval'),(512,0,512,512),'b'),(frond(),(0,512,1024,256),'f')):
        c,nn=shoot(M,w,h,x,n); a=c[...,3]; rgb=c[...,:3]/np.maximum(a[...,None],1e-4)*(a[...,None]>.004); nr=nn[...,:3]/np.maximum(a[...,None],1e-4); A[y:y+h,x:x+w,:3]=spread(rgb,a); A[y:y+h,x:x+w,3]=a; q=nr*2-1; q[...,0]=np.maximum(q[...,0],.15); q/=np.linalg.norm(q,axis=2,keepdims=True)+1e-6; k=np.clip(a*3,0,1)[...,None]; q=q*k+np.array([1,0,0])*(1-k); N[y:y+h,x:x+w]=q*.5+.5; print(n,'cover',round(float((a>.4).mean()),3),flush=True)
    A[...,:3]=np.sqrt(np.clip(A[...,:3],0,1)); u=lambda i:np.clip(i*255+.5,0,255).astype(np.uint8); cv2.imwrite(O+'leaves.webp',u(A),[cv2.IMWRITE_WEBP_QUALITY,86]); cv2.imwrite(O+'leaves_n.jpg',u(N),[cv2.IMWRITE_JPEG_QUALITY,86,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111]); print([os.path.getsize(O+f)//1024 for f in('leaves.webp','leaves_n.jpg')],'KB')
    bg=np.full((1024,768,3),.55,np.float32); a=A[...,3:]; cv2.imwrite('/tmp/leaves.png',np.hstack([u(bg*(1-a)+A[...,:3]*a),u(N)]))
