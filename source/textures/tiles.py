# three small tiles: grunge.jpg (weathering, clouds, mist), ripple.jpg (water) and paan.jpg (the splat on the lens)
import numpy as np, cv2; from scipy.ndimage import gaussian_filter as gf
O='../../'
def tn(n,s,seed): g=np.random.default_rng(seed).standard_normal((n,n)).astype(np.float32); g=gf(g,s,mode='wrap'); return (g-g.mean())/g.std() # tileable blur noise
def fbm(n,s0,oc,seed,p=.55): return sum(tn(n,s0/2**i,seed+i)*p**i for i in range(oc))/sum(p**i for i in range(oc))
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); u8=lambda a:np.clip(a*255+.5,0,255).astype(np.uint8)
def normal(h,k): gx=(np.roll(h,-1,1)-np.roll(h,1,1))*k; gy=(np.roll(h,-1,0)-np.roll(h,1,0))*k; n=np.dstack([-gx,gy,np.ones_like(h)]); return n/np.linalg.norm(n,axis=2,keepdims=True)
# weathering tile: R blotches, G rain streaks, B grain
n=512; st=gf(np.random.default_rng(1).standard_normal((n,n)).astype(np.float32),(46,1.6),mode='wrap'); st/=st.std(); st=st+gf(np.random.default_rng(2).standard_normal((n,n)).astype(np.float32),(90,4),mode='wrap')/gf(np.random.default_rng(2).standard_normal((n,n)).astype(np.float32),(90,4),mode='wrap').std()
g=np.dstack([ss(-1.6,1.8,fbm(n,42,6,11)),ss(-.4,2.6,st*.8+fbm(n,30,3,31)*.5),ss(-2.4,2.4,tn(n,.8,5)+tn(n,2.2,6)*.7)]); cv2.imwrite(O+'grunge.jpg',u8(g)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,86])
# water / fine asphalt normals share one tile: RG ripples, B unused
n=256; w=normal(fbm(n,16,4,201,.6),2.2); cv2.imwrite(O+'ripple.jpg',u8(np.dstack([w[...,0]*.5+.5,w[...,1]*.5+.5,ss(-2,2,tn(n,.9,210))]))[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111])
# paan on the lens: thickness maps, two variants side by side
def splat(seed,w=384,h=768):
    q=np.random.default_rng(seed); yy,xx=np.mgrid[0:h,0:w]/float(w); H=np.zeros((h,w)); cx,cy=.5,.86; blob=lambda x,y,r,k=1.:k*np.clip(1-((xx-x)**2+(yy-y)**2)/r/r,0,None)
    for i in range(46): a=q.random()*2*np.pi; d=q.random()**.55; H+=blob(cx+np.cos(a)*d*.47,cy+np.sin(a)*d*.42,q.uniform(.10,.24),q.uniform(.5,1.))
    for i in range(34): a=q.random()*2*np.pi; d=q.uniform(1.,1.75); H+=blob(cx+np.cos(a)*d*.47,cy+np.sin(a)*d*.42,q.uniform(.012,.055),1.5)
    for i in range(15):
        x=cx+q.uniform(-.44,.44); y1=cy+q.uniform(.42,.98); wd=q.uniform(.012,.030); y0=cy; k=np.clip(1-((xx-x-.006*np.sin(yy*14+i))/wd)**2,0,None)*ss(y0-.05,y0+.05,yy)*ss(y1+.01,y1-.01,yy); H+=k*.55+blob(x,y1,wd*1.6,1.3)
    H=gf(H,2.2)+.10*ss(.1,.6,H)*fbm(max(h,w),16,3,seed+300)[:h,:w]; return np.clip(H/2.6,0,1)
cv2.imwrite(O+'paan.jpg',u8(np.hstack([splat(3),splat(8)])),[cv2.IMWRITE_JPEG_QUALITY,88])
