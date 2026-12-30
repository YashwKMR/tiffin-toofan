from rider import *; from bike import *; from view import view; from PIL import Image; import pickle, sys
from scipy.spatial import ConvexHull
POSES=('ride','sip','back','fwd'); SPICE=dict(rough=.92)
def lattice(a,b): # triangles for an a x b lattice closed both ways
    I,J=np.meshgrid(np.arange(a),np.arange(b),indexing='ij'); s=lambda i,j:((i%a)*b+j%b).ravel(); return np.concatenate([np.stack([s(I,J),s(I+1,J+1),s(I+1,J)],1),np.stack([s(I,J),s(I,J+1),s(I+1,J+1)],1)])
def band_v(loop,gv,up,r,n=6,sq=1.5):
    P=smooth_loop(gv[loop],2); T=norm_(np.roll(P,-1,0)-np.roll(P,1,0)); O=P-P.mean(0); O=norm_(O-T*(O*T).sum(1,keepdims=True)); U=np.cross(T,O); a=np.linspace(0,2*np.pi,n,endpoint=False); return (P[:,None]+U[:,None]*(up+r*sq*np.sin(a))[None,:,None]+O[:,None]*(r*np.cos(a))[None,:,None]).reshape(-1,3)
class Shirt: # draped garment plus its trims, evaluated for any drape
    def __init__(s,g,q0,rest,c=WHITE,cuff=.0062,collar=True,placket=True,pocket=True,trim=None,neck_y=1.38):
        s.t=np.concatenate([g[:,:3],g[:,[0,2,3]]]); L=open_loops(g); s.b=[]; top=max(L,key=lambda l:rest[l,1].mean()); hem=min(L,key=lambda l:rest[l,1].mean()); c=hexc(c); trim=hexc(trim) if trim is not None else c*.95; s.C=[]; s.parts=[]
        n=len(rest); s.C.append(np.tile(c,(n,1))*(1+(noise3(rest,30,3,2)[:,None]-.5)*.07)); s.T=[s.t]; off=n
        for l in L:
            if l is hem: continue
            if l is top and not collar: s.b.append((l,.0,.004,6)); 
            elif l is top: s.b.append((l,.010,.0045,8))
            else: s.b.append((l,.0,cuff,7))
            k=s.b[-1][3]; s.T.append(lattice(len(l),k)+off); s.C.append(np.tile(trim,(len(l)*k,1))); off+=len(l)*k
        s.f=[]
        def patch(xs,ys,o,col,z=-1):
            nonlocal off
            P=np.array([[x,y,z*.4] for y in ys for x in xs]); fr=rest.copy(); from mathutils.bvhtree import BVHTree; from mathutils import Vector; b=BVHTree.FromPolygons(rest.tolist(),s.t.tolist()); H=np.array([b.ray_cast(Vector(p),Vector((0,0,-z)))[0] or p for p in P]); s.f.append(Follow(H,rest,s.t,np.full(len(P),o))); a,m=len(ys),len(xs); I,J=np.meshgrid(np.arange(a-1),np.arange(m-1),indexing='ij'); q=(I*m+J).ravel(); t=np.concatenate([np.stack([q,q+1,q+m+1],1),np.stack([q,q+m+1,q+m],1)]); s.T.append(t+off); off+=len(P); col=np.asarray(col); s.C.append(np.tile(col,(len(P),1)) if col.ndim==1 else col)
        if placket:
            xs=np.array([-.0165,-.0135,-.012,0,.012,.0135,.0165]); ys=np.linspace(1.405,1.17,26); sh=np.tile(np.array([.72,.97,1.,1.,1.,.97,.72]),(26,1)); cc=(c*.985)[None,None]*sh[:,:,None]; patch(xs,ys,.005,cc.reshape(-1,3))
            for y in(1.375,1.315,1.255): patch(np.linspace(-.0052,.0052,4),np.linspace(y+.0052,y-.0052,4),.0065,np.array([.80,.76,.66]))
        if pocket:
            xs=np.linspace(-.118,-.045,9); ys=np.linspace(1.325,1.235,11); sh=np.ones((11,9)); sh[0]=sh[-1]=.70; sh[:,0]=sh[:,-1]=.70; sh[1]=.9; patch(xs,ys,.0035,((c*.99)[None,None]*sh[:,:,None]).reshape(-1,3)); patch(np.linspace(-.070,-.063,3),np.linspace(1.348,1.31,5),.0075,np.array([.07,.13,.42]))
        s.tt=np.concatenate(s.T); s.c=np.concatenate(s.C)
    def at(s,gv): v=np.concatenate([gv]+[band_v(l,gv,u,r,k) for l,u,r,k in s.b]+[f.at(gv) for f in s.f]); return v,normals(v,s.tt)
    def p(s,gv,**k): v,n=s.at(gv); return part(v,s.tt,n,s.c,**{**SPICE,**k})
def gamcha(h): # cotton scarf round the neck
    a=np.linspace(0,2*np.pi,49)[:-1]; P=np.stack([.090*np.sin(a),1.437+.016*np.cos(a)-.030*np.maximum(0,-np.cos(a))**3,-.006+np.where(np.cos(a)>0,.080,.102)*np.cos(a)],1); T=norm_(np.roll(P,-1,0)-np.roll(P,1,0)); O=norm_(P-[0,1.44,-.006]); O=norm_(O-T*(O*T).sum(1,keepdims=True)); U=np.cross(T,O); b=np.linspace(0,2*np.pi,14,endpoint=False); v=np.array([[p+o*.017*np.cos(x)*(1+.16*np.sin(5*x+i*.9))+u*.026*np.sin(x)*(1+.12*np.sin(4*x+i*.7)) for x in b] for i,(p,o,u) in enumerate(zip(P,O,U))]).reshape(-1,3); v+=(noise3(v,70,2,6)[:,None]-.5)*.006; t=lattice(48,14); red=hexc('#c8321f'); w=np.array([[1 if (i%6==0 or j%7==0) else 0 for j in range(14)] for i in range(48)]).ravel()[:,None]; return part(v+[0,0,-.012],t,normals(v,t),red*(1-w*.55)+np.array([.95,.9,.8])*w*.55,.95)
def chai(): # cutting chai: a small fluted glass, half full
    f=lambda r,a:r*(1+.022*np.cos(a*10)); a=np.linspace(0,2*np.pi,40,endpoint=False); g=lambda prof,c,**k:grid(np.array([[[f(r,x)*np.cos(x),y,f(r,x)*np.sin(x)] for x in a] for r,y in prof]),c,40,wrap=True,**k)
    tea=join(g([(.0,.006),(.0225,.006),(.0278,.062)],'#6e3a17',rough=.10),move(disc(.0276,'#94562a',40,'y',.001,rough=.10),0,.0625,0)); gl=join(g([(.0245,.0),(.0252,.004),(.0325,.086)],'#e9f3f0',rough=.05),g([(.0305,.086),(.027,.052)],'#e9f3f0',rough=.05)); return tea,gl
def chappal(h,side): # leather sandal shaped from the foot itself, standing pose
    b=np.unique(tris(F['body'])); w=WM[b][:,[BN.index(x) for x in BN if (x.startswith('foot') or x.startswith('toe')) and x.endswith(side)]].sum(1)>.5; f=h.v[b][w]; f=f[f[:,1]<.06]; H=f[ConvexHull(f[:,[0,2]]).vertices][:,[0,2]]; c=H.mean(0); a=np.linspace(0,2*np.pi,36,endpoint=False); R=hull_r(H,c,a); R=(R+np.roll(R,1)+np.roll(R,-1))/3; ring_=lambda s,y:np.stack([c[0]+R*s*np.cos(a)*.98,np.full(36,y),c[1]+R*s*np.sin(a)],1); m=lambda y:np.tile([c[0],y,c[1]],(36,1)); sole=grid(np.array([m(-.016),ring_(1.03,-.016),ring_(1.06,-.013),ring_(1.06,-.004),ring_(1.03,-.001),m(-.001)]),'#4b2c17',40,wrap=True,rough=.7); out=[sole]
    b=h.v[b][w0] if False else h.v[b]; zc=lambda t:c[1]+t*np.ptp(H[:,1])/2
    for t0,wd in((-.42,.020),(-.10,.016)):
        P=[]
        for dz in(-wd,-wd*.9,wd*.9,wd):
            s=b[(np.abs(b[:,2]-zc(t0)-dz)<.012)&(b[:,1]<.12)&(np.sign(b[:,0])==np.sign(c[0]))]; x0,x1=s[:,0].min()-.004,s[:,0].max()+.004; row=[]
            for u in np.linspace(0,1,15): x=x0+(x1-x0)*u; q=s[np.abs(s[:,0]-x)<.012]; row.append([x,(q[:,1].max() if len(q) else 0)*np.sin(np.pi*min(max(u,.06),.94))**.35+(.004 if abs(dz)<wd else .001),zc(t0)+dz])
            row=np.array(row); row[:,1]=np.convolve(np.r_[row[0,1],row[:,1],row[-1,1]],[.25,.5,.25],'valid'); row[0,1]=row[-1,1]=-.004; P.append(row)
        out.append(grid(np.array(P),'#6a3f20',60,flip=False,rough=.6)); out.append(grid(np.array(P),'#6a3f20',60,flip=True,rough=.6))
    return join(out)
def outside(v,gv,t,d=.004): # keep the scarf on top of the kurta
    from mathutils.bvhtree import BVHTree; from mathutils import Vector; b=BVHTree.FromPolygons(gv.tolist(),t.tolist()); n=normals(gv,t); o=v.copy()
    for i,p in enumerate(v):
        l,_,f,ds=b.find_nearest(Vector(p)); m=n[t[f]].mean(0); l=np.array(l); e=(p-l)@m
        if e<d and ds<.05: o[i]=p+m*(d-e)
    return o
def hang(gv,rest,t,top=1.0,hem=.585):
    """The solver leaves the back panel stuck to the seat. Below its widest point let it fall straight over the saddle, with folds, and lift the rest clear of the trousers."""
    v=gv.copy(); d=np.clip((top-rest[:,1])/(top-hem),0,1); on=rest[:,1]<top+.05; th=np.arctan2(rest[:,0],rest[:,2]+.01); wb=(1-SS(.75,1.75,np.abs(th)))*on
    n=normals(gv,t); v+=n*(.010*SS(1.08,.95,rest[:,1]))[:,None]; I=np.where(on&(wb>0))[0]; fold=.016*np.cos(th*9.5+.8*np.sin(3*th))+.008*np.cos(th*21+1.3)
    for i in I:
        k=np.exp(-((th[I]-th[i])/.10)**2); m=k>.05; j=I[m]; z=gv[j,2]+.02*np.log(k[m]); a=j[np.argmax(z)]; zm,ym,dm=max(gv[a,2],.345-.9*max(0,abs(gv[i,0])-.10)),gv[a,1],d[a]; e=max(0,d[i]-dm); f=SS(0,.40,e)
        arc=e*(top-hem)*1.03; q=np.array([gv[a,0]+(gv[i,0]-gv[a,0])*.3+np.sin(th[i])*.10*e,ym-arc,zm+.012+.05*e+fold[i]*f]); w=wb[i]*SS(-.12,.16,d[i]-dm); c=gv[i]+[0,0,.008*SS(0,.3,d[i])+fold[i]*.35*SS(0,.5,d[i])]; v[i]=v[i]*(1-wb[i])+(c*(1-w/max(wb[i],1e-6))+q*w/max(wb[i],1e-6))*wb[i]
    s=smooth(v,t,5,.5); k=(SS(1.10,1.0,rest[:,1])*(1-.75*SS(.35,.7,d)))[:,None]; return v*(1-k)+s*k
def build():
    h=Human(**RIDER); k=np.load('kurta2.npz'); from dress import Tunic; hd=head_bits(h); sc=gamcha(h); V={p:riding(h,p) for p in POSES}; g=Tunic(h,neck=1.468,hem=.585); rest=g.on(h.v); sh=Shirt(g.q,g.q0,rest); res={}
    keep=lambda c:(1.36<c[1]<1.632 and abs(c[0])<.2) or abs(c[0])>.285 # nothing under the cap, where it would poke through
    ridge=lambda P,f,sd:(1-np.abs(2*noise3(P,f,2,sd)-1))**2; tw=rest@np.array([[1,.35,0],[-.35,1,0],[0,0,1.]]); crease=((ridge(tw*[1,.42,1],17,4)-.45)*.0085+(ridge(rest*[.55,1,1],23,9)-.45)*.0055)[:,None]*(1-.6*SS(.05,.0,np.abs(rest[:,0]))*(rest[:,2]<0))[:,None]
    for p in POSES:
        v=riding(h,p); s,_=skin(h,v,keep); gv=smooth(hang(smooth(k[p],sh.t,2),rest,sh.t),sh.t,1,.3); gv=gv+normals(gv,sh.t)*crease; q=rigid(sc,h,'spine01'); q['v']=outside(q['v'],gv,sh.t); res[p]=join(s,rigid(hd,h,'head'),sh.p(gv),q)
        if p=='sip': ctr=np.mean([h.at('finger3-1.R'),h.at('finger3-2.R'),h.at('finger3-3.R',True),h.at('finger1-3.R',True)],0); mouth=h.G['head'][0].apply([0,1.4995,-.153])+h.G['head'][1]; print('hand centre',np.round(ctr,3),'mouth',np.round(mouth,3))
    v=riding(h,'ride'); leg=[f for f in quad('helper-tights') if h.v[f,1].mean()<1.0 and h.v[f,1].min()>.075]; gp=Garment(h,leg,lambda p:.012+.026*np.clip((.75-p[:,1])/.45,0,1),lambda p:(p[:,1]>.93).astype(float)); py=smooth(np.load('py.npy'),gp.t,2); ry=gp.S@h.v[gp.idx]; n=normals(py,gp.t); py=py-n*(.016*SS(.74,.86,ry[:,1]))[:,None]; cz=ry[gp.t].mean(1); keepf=cz[:,1]<np.where(cz[:,2]<.0,.945,.875); pj=part(py,gp.t[keepf],normals(py,gp.t),hexc(WHITE)*.97*(1-.20*SS(.35,.08,ry[:,1])[:,None]*(.6+noise3(ry,25)[:,None])),.92)
    B7=lambda w:np.stack([sum(w[:,BN.index(b)] for b in BN if b[-1]==sd and b.startswith(k)) for sd in 'LR' for k in(('upperleg',),('lowerleg',),('foot','toe'))],1); wp=B7(gp.w)
    fs,u=skin(h,v,lambda c:c[1]<.16); wf=B7(WM[u]); sand=[]; ws=[]
    for i,sd in enumerate('LR'): q=rigid(chappal(h,sd),h,'foot.'+sd); sand.append(q); w=np.zeros((len(q['v']),6)); w[:,i*3+2]=1; ws.append(w)
    seat=move(ell(.122,.052,.125,WHITE,20,rough=.92),0,.915,.150); seat['c']=seat['c']*.97; low=join(pj,fs,*sand,seat); W6=np.concatenate([wp,wf]+ws+[np.zeros((len(seat['v']),6))]); # seat: cloth between the legs, so no gap opens while he pedals
    W6=np.c_[np.clip(1-W6.sum(1),0,1),W6]
    J={sd:[h.at(b+'.'+sd).tolist() for b in('upperleg01','lowerleg01','foot')] for sd in 'LR'}
    fr,wh,cr=cycle(); return h,res,low,W6,J,fr,wh,cr,ctr,mouth
if __name__=='__main__':
    h,res,low,W6,J,fr,wh,cr,ctr,mouth=build(); pickle.dump((res,low,W6,J,fr,wh,cr,ctr,mouth),open('rider.pkl','wb')); print({p:len(r['v']) for p,r in res.items()},'lower',len(low['v']),'bike',len(fr['v']),len(wh['v']),len(cr['v'])); print(J)
    if '-v' in sys.argv:
        scn=lambda p:join(res[p],low,fr,move(wh,0,.345,-.70),move(wh,0,.345,.45),move(cr,0,.30,CZ,rot=(np.pi/2,0,0))); ims=[]
        for d,c,z in(((.12,.35,1),(0,1.05,.1),1.15),((.9,.3,.7),(0,1.0,.1),1.15),((-1,.2,-.2),(0,1.0,.0),1.15)): a=scn('ride'); view({'a':(a['v'],a['t'],a['c'])},'/tmp/a.png',res=(620,620),spp=16,d=d,c=c,size=z); ims.append(Image.open('/tmp/a.png').convert('RGB'))
        w=Image.new('RGB',(1860,620)); [w.paste(i,(620*k,0)) for k,i in enumerate(ims)]; w.save('h.png')
