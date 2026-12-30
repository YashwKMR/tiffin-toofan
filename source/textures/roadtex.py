# road map, 11 m x 11 m: red = tone (0.5 neutral), green = cracks and joints, blue = wetness (above ~0.53 stands water)
import numpy as np, cv2; from scipy.ndimage import gaussian_filter as gf; from surf import ss,u8
O='../../'; n=1024; m=n/11
def tn(s,seed): g=gf(np.random.default_rng(seed).standard_normal((n,n)).astype(np.float32),s,mode='wrap'); return (g-g.mean())/g.std()
def fbm(s0,oc,seed,p=.55): return sum(tn(max(s0/2**i,.35),seed+i)*p**i for i in range(oc))/sum(p**i for i in range(oc))
yy,xx=np.mgrid[0:n,0:n]; X=(xx+.5)/m-5.5; Yv=(yy+.5)/m
big=fbm(70,5,51); track=np.exp(-((np.abs(np.abs(X)-3.6)-.62)/.30)**2)+np.exp(-((np.abs(np.abs(X)-1.2)-.62)/.30)**2)
wet=fbm(95,5,61)+track*.30+ss(4.4,5.4,np.abs(X))*1.15; puddle=ss(1.15,1.45,wet); damp=ss(-.7,1.1,wet)
tone=.5+.045*big-.045*track+.020*tn(1.2,41); crack=np.zeros((n,n))
q=np.random.default_rng(5)
for i,(x,y,w,h,k) in enumerate([(-3.9,2.4,1.9,2.6,.62),(1.5,7.1,2.4,1.3,.72),(3.7,4.0,1.2,3.1,.58),(-1.0,9.3,1.4,1.6,1.22),(0.2,3.6,.9,4.2,1.14)]): # repairs: dark fresh tar or paler old patches
    e=tn(9,70+i)*.05+tn(2,90+i)*.012; d=np.maximum(np.abs(X-x)-w/2,np.abs(Yv-y)-h/2)+e; inn=ss(.02,-.02,d); tone=tone*(1-inn)+(tone*k+.01*tn(3,80+i))*inn; crack=np.maximum(crack,ss(.035,.0,np.abs(d))*.75)
cr=np.abs(fbm(74,6,81,.6)); c1=ss(.020,.0,cr)*ss(-.1,.6,fbm(120,2,91)); cr2=np.abs(fbm(30,5,181,.6)); gator=ss(.05,.0,cr2)*ss(.95,1.5,fbm(110,3,191)); crack=np.maximum(crack,np.maximum(c1,gator*.9))
for i in range(15): # oil drips and gum
    x,y,r=q.choice([-3.6,-1.2,1.2,3.6])+q.normal(0,.22),q.uniform(0,11),q.uniform(.04,.20); d=np.hypot(X-x,np.minimum(np.abs(Yv-y),11-np.abs(Yv-y)))/r+tn(4,300+i)*.25; tone*=1-.34*ss(1.2,.2,d)
for cx,cy in((-2.75,1.6),(3.0,8.6)): # manholes with a cast pattern
    d=np.hypot(X-cx,Yv-cy); k=ss(.345,.335,d); rg=ss(.022,.0,np.abs(d-.335)); wv=((np.sin(xx*.55)*np.sin(yy*.55))>.05)*1.; tone=tone*(1-k)+k*(.42+.20*wv); crack=np.maximum(crack*(1-k),np.maximum(rg*.9,k*(1-wv)*.35)); wet=wet*(1-k)+k*-.2
puddle=ss(1.15,1.45,wet); damp=ss(-.7,1.1,wet); B=damp*.45+puddle*.55
cv2.imwrite(O+'road.jpg',np.dstack([u8(np.clip(B,0,1)),u8(np.clip(gf(crack,.45),0,1)),u8(np.clip(tone,0,1))]),[cv2.IMWRITE_JPEG_QUALITY,88,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111])
import os; print(os.path.getsize(O+'road.jpg')//1024,'KB')
