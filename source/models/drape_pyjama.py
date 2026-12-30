from dress import *; from view import view; from PIL import Image; import time
h=Human(**RIDER); v=h.v; sk=np.unique(tris(F['helper-skirt'])); ti=np.unique(tris(F['helper-tights']))
top=sk[v[sk,1]>1.0]; d=np.linalg.norm(v[top][:,None]-v[ti][None],axis=2); print('skirt top verts',len(top),'nearest tights dist mm',np.round(np.sort(d.min(1))[:12]*1000,2),'max',round(d.min(1).max()*1000,1))
# pyjama: legs of the shell, loose from the knee down
leg=[f for f in quad('helper-tights') if v[f,1].mean()<1.0 and v[f,1].min()>.075]
gp=Garment(h,leg,lambda p:.012+.026*np.clip((.75-p[:,1])/.45,0,1),lambda p:(p[:,1]>.93).astype(float))
fr=[riding(h,'ride',t=min(1,max(.001,(f-1)/36))) if f>1 else h.v for f in range(1,62)]
t0=time.time(); (py,)=drape(gp,fr,wind=1.2,shrink=-.05); print('drape s',round(time.time()-t0,1),'verts',len(py)); np.save('py.npy',py)
ims=[]
for k in (dict(d=(-.8,.35,-1),c=(0,.7,0),size=1.3),dict(d=(.6,.5,1),c=(0,.7,0),size=1.3)): view({'p':(py,gp.t,(.86,.85,.8)),'b':(fr[-1],tris(F['body']),(.5,.33,.22))},'/tmp/a.png',res=(620,620),**k); ims.append(Image.open('/tmp/a.png').convert('RGB'))
w=Image.new('RGB',(1240,620)); [w.paste(i,(620*k,0)) for k,i in enumerate(ims)]; w.save('h.png')
