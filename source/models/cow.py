from kit import *; from skimage.measure import marching_cubes; import fast_simplification as fs
def seg(p,a,b,ra,rb): # rounded cone distance
    a,b=np.array(a,float),np.array(b,float); d=b-a; t=np.clip(((p-a)@d)/(d@d),0,1); return np.linalg.norm(p-a-t[...,None]*d,axis=-1)-(ra+(rb-ra)*t)
def elp(p,c,r): q=(p-np.array(c))/np.array(r); k=np.linalg.norm(q,axis=-1); return (k-1)*np.min(r)*np.where(k<1,1,np.clip(k,1,1.6)/k*1.0)
def sm(a,b,k): h=np.clip(.5+.5*(b-a)/k,0,1); return b+(a-b)*h-k*h*(1-h)
def sdf(p):
    x=np.abs(p[...,0]); P=np.stack([x,p[...,1],p[...,2]],-1)
    d=elp(P,(0,.98,.12),(.30,.34,.74)); d=sm(d,elp(P,(0,.90,.10),(.31,.32,.46)),.12); d=sm(d,elp(P,(.10,1.08,.62),(.20,.23,.24)),.10); d=sm(d,elp(P,(.07,1.03,-.40),(.22,.33,.26)),.12); d=sm(d,elp(P,(0,1.34,-.33),(.12,.19,.19)),.09) # barrel, hips, shoulder, hump
    d=sm(d,seg(P,(0,1.10,-.50),(0,1.40,-.92),.20,.125),.12); d=sm(d,elp(P,(0,.86,-.62),(.045,.27,.20)),.09); d=sm(d,elp(P,(0,1.05,-.80),(.035,.20,.10)),.08) # neck, dewlap
    d=sm(d,seg(P,(0,1.46,-.97),(0,1.25,-1.32),.115,.072),.06); d=sm(d,elp(P,(0,1.215,-1.36),(.082,.062,.075)),.04); d=sm(d,elp(P,(.052,1.42,-1.05),(.05,.05,.06)),.04); d=sm(d,elp(P,(0,1.49,-.95),(.10,.05,.07)),.04) # head, muzzle, brow, poll
    d=np.minimum(d,elp(P,(.215,1.40,-.93),(.115,.030,.055))) ; d=sm(d,seg(P,(.09,1.43,-.95),(.15,1.42,-.93),.03,.03),.03)
    for z,yk,kz,h in((-.42,.48,-.43,.0),(.64,.55,.74,.0)):
        d=sm(d,seg(P,(.155,.86,z),(.145,yk,kz),.105 if z<0 else .125,.058),.07); d=sm(d,seg(P,(.145,yk,kz),(.140,.13,z+(.0 if z<0 else .05)),.052,.038),.04); d=sm(d,elp(P,(.140,.075,z+(-.015 if z<0 else .035)),(.052,.07,.062)),.03)
    return sm(d,elp(P,(0,.70,.42),(.12,.09,.13)),.06)
def cow():
    lo=np.array([-.38,-.01,-1.50]); hi=np.array([.38,1.62,1.0]); s=.0145; ax=[np.arange(a,b,s) for a,b in zip(lo,hi)]; G=np.stack(np.meshgrid(*ax,indexing='ij'),-1); D=sdf(G); v,t,_,_=marching_cubes(D,0,spacing=(s,)*3); v=v+lo; v,t=fs.simplify(v.astype(np.float32),t.astype(np.int32)[:,::-1],1-11000/len(t),agg=3); v=v.astype(float); e=.004; n=np.stack([sdf(v+np.eye(3)[i]*e)-sdf(v-np.eye(3)[i]*e) for i in range(3)],1); n/=np.linalg.norm(n,axis=1,keepdims=True)
    t=np.asarray(t); f=np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]]); t=t[:,::-1] if (f*n[t[:,0]]).sum()<0 else t
    x,y,z=np.abs(v[:,0]),v[:,1],v[:,2]; w=lambda a,b,q:(lambda u:u*u*(3-2*u))(np.clip((q-a)/(b-a),0,1)); mx=lambda c,k,m:c*(1-m[:,None])+hexc(k)*m[:,None]; nz=noise3(v,9,4,2)
    c=np.tile(hexc('#d9cfbe'),(len(v),1))*(.86+.28*nz)[:,None]; c=mx(c,'#8d8377',w(1.20,1.45,y)*w(-.10,-.28,z)*w(-.62,-.45,z)*.75); c=mx(c,'#9b8f80',w(-.55,-.85,z)*.35); c=mx(c,'#3a332d',w(-1.30,-1.36,z)*.9); c=mx(c,'#2b2521',np.exp(-((x-.085)**2/.0006+(y-1.41)**2/.0006+(z+1.09)**2/.0012))*.9); c=mx(c,'#6b5d50',w(.16,.05,y)*.6); c=mx(c,'#26201c',w(.105,.085,y)); c=mx(c,'#a79884',w(.80,.62,y)*.35); c=mx(c,'#c9a292',w(.15,.23,x)*w(1.36,1.42,y)*w(-1.02,-.86,-np.abs(z))*0)
    p=[part(v,t,n,np.clip(c,0,1),.78)]
    p+=both(tube(bez((.085,1.50,-.93),(.20,1.60,-.95),(.235,1.80,-1.02),(.17,1.97,-1.06),n=16),np.linspace(.034,.008,16),'#4b4038',10,rough=.35))
    for q in p[1:]: k=w(1.72,1.80,q['v'][:,1]); q['c']=mx(q['c'],'#c2531f',k) # painted horn tips
    p+=both(move(ell(.021,.021,.021,'#0d0907',12,rough=.05),.102,1.408,-1.09)); p+=[tube(bez((0,1.20,.84),(.02,1.10,1.0),(.03,.70,.97),(.02,.52,.95),n=14),np.r_[np.linspace(.03,.012,12),.014,.016],'#cfc4b2',8,rough=.8),move(ell(.035,.12,.035,'#241d19',10,rough=.9),.02,.43,.95)]
    # marigold garland
    a=np.linspace(0,2*np.pi,30,endpoint=False); 
    for i,q in enumerate(a): p.append(move(ell(.040,.036,.040,('#f08a12','#f6b81c','#e9720e')[i%3],7,rough=.9),.215*np.sin(q),1.13-.30*np.cos(q)*.95+.02,-.66-.10*np.cos(q)+.0))
    return join(p)
if __name__=='__main__':
    import pickle; from view import view; c=cow(); print('cow tris',len(c['t'])); pickle.dump(c,open('cow.pkl','wb')); from PIL import Image; I=[]
    for d in((-1,.25,-.7),(.5,.4,1)): view({'a':(c['v'],c['t'],c['c'])},'/tmp/a.png',d=d,c=(0,1.0,-.15),size=2.7,res=(760,560),spp=16); I.append(Image.open('/tmp/a.png').convert('RGB'))
    w=Image.new('RGB',(1520,560)); w.paste(I[0],(0,0)); w.paste(I[1],(760,0)); w.save('h2.png')
