# Sixteen tileable surface layers in one 4x4 sheet. surf_a.jpg: normal x, normal y, brightness. surf_b.jpg: how far the under-coat shows.
import numpy as np, cv2, sys
from scipy.ndimage import gaussian_filter as gf, distance_transform_edt as edt
from scipy.spatial import cKDTree
O='../../'; N=512
def tn(s,seed,n=N): g=gf(np.random.default_rng(seed).standard_normal((n,n)).astype(np.float32),s,mode='wrap'); return (g-g.mean())/g.std()
def fbm(s0,oc,seed,p=.55): return sum(tn(np.maximum(np.array(s0)/2**i,.3),seed*97+i)*p**i for i in range(oc))/np.sqrt(sum(p**(2*i) for i in range(oc)))
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); u8=lambda a:np.clip(a*255+.5,0,255).astype(np.uint8)
Y,X=np.mgrid[0:N,0:N].astype(np.float32); R=np.random.default_rng
def normal(h,k): # h in centimetres-like units, k scales the slope; image y runs down, texture v runs up
    gx=(np.roll(h,-1,1)-np.roll(h,1,1))*k; gy=(np.roll(h,-1,0)-np.roll(h,1,0))*k; q=1/np.sqrt(gx*gx+gy*gy+1); return -gx*q,gy*q
def cells(n,seed): # wrapped Voronoi: nearest two distances and the owner
    p=R(seed).random((n,2))*N; q=np.concatenate([p+[a*N,b*N] for a in(-1,0,1) for b in(-1,0,1)]); d,i=cKDTree(q).query(np.stack([X.ravel(),Y.ravel()],1),k=2); return d[:,0].reshape(N,N),d[:,1].reshape(N,N),(i[:,0]%n).reshape(N,N)
def cracks(seed,w=.030,area=.4): return ss(w,0,np.abs(fbm(64,5,seed)))*ss(area,area+.9,fbm(90,2,seed+50))
def chips(seed,level,s=30): f=fbm(s,6,seed,.62); return ss(level,level+.10,f),f
L=[None]*16
def put(i,h,k,lum,mask): L[i]=(*normal(h.astype(np.float32),k),np.clip(lum*.5,0,1),np.clip(mask,0,1))
warp=lambda a,seed,d,s:cv2.remap(np.tile(a.astype(np.float32),(3,3)),(X+N+tn(s,seed)*d).astype(np.float32),(Y+N+tn(s,seed+1)*d).astype(np.float32),cv2.INTER_LINEAR)
if __name__=='__main__':
    # 0 plain: barely there, for skin, glass, smooth plastic
    put(0,fbm(6,4,1)*.05,.5,1+.03*fbm(40,4,2),0*X)
    # 1 painted plaster, a little tired
    m,f=chips(11,1.75); s2,_=chips(12,2.35,7); m=np.maximum(m,s2*.9); cr=cracks(13); tro=gf(R(14).standard_normal((N,N)).astype(np.float32),(3,16),mode='wrap'); tro/=tro.std()
    h=fbm(46,5,15)*.55+tro*.10+tn(1.0,16)*.07-m*.75-cr*.9; edge=ss(.0,.5,gf(m,1.4))*(1-m); put(1,h,.75,(1+.075*fbm(60,5,17)+.022*tn(1.1,18)+.03*tro)*(1-.42*cr)*(1+.10*edge)*(1-.10*m+.06*m*tn(2,19)),m)
    # 2 old plaster, paint gone in sheets, brick showing in the deepest patches
    def bricks(cols,rows,joint,seed,jit=2.2):
        bw,bh=N/cols,N/rows; x=X+tn(9,seed)*jit*.4; y=Y+tn(9,seed+1)*jit*.4; r=np.floor(y/bh).astype(int); xx=x+(r%2)*bw/2; c=np.floor(xx/bw).astype(int); fx=xx-c*bw; fy=y-r*bh; d=np.minimum(np.minimum(fx,bw-fx),np.minimum(fy,bh-fy)); return d,(c%cols)*131+(r%rows)*17
    d,idx=bricks(9,24,3,21); bj=ss(1.2,3.6,d+tn(2,23)*.8); m,f=chips(24,.52,44); deep=ss(1.25,1.35,f+.10*tn(5,25)); cr=cracks(26,.035,.1); rb=R(27).random(9000)[idx%9000]
    h=fbm(40,5,28)*.6+tn(1.1,29)*.08-m*1.25-cr*.9*(1-m)+deep*(bj*1.5-1.6)+m*(1-deep)*(tn(2.2,30)*.22); edge=ss(.0,.5,gf(m,1.6))*(1-m)
    put(2,h,.72,(1+.10*fbm(60,5,31)+.02*tn(1.1,32))*(1-.42*cr*(1-m))*(1+.16*edge)*np.where(m>.5,(1+.13*tn(3,33)+.07*tn(1,34))*(1-.40*deep*(1-bj*(.72+.5*rb))),1),m*(1-.0*deep))
    # 3 brickwork
    d,idx=bricks(8,24,3,41,3.); j=ss(1.0,4.2,d+tn(1.8,43)*1.0+tn(6,44)*.6); rb=R(45).random(9000)[idx%9000]; pit=ss(1.5,2.6,tn(1.8,46)); h=j*1.7+tn(1.3,47)*.18*j-pit*.6*j+(rb-.5)*.5*j; put(3,h,.80,np.where(j>.5,(.66+.66*rb)*(1+.10*tn(2.4,48)+.05*tn(1,49)-.22*pit),1.)*(1+.08*fbm(70,4,50)),1-j)
    # 4 rock-faced stone blocks in courses
    rows=6; bh=N/rows; r=np.floor(Y/bh).astype(int); q=R(61); cid=np.zeros((N,N),int); dx=np.zeros((N,N),np.float32)
    for k in range(rows):
        w=q.uniform(.7,1.4,5); e=np.r_[0,np.cumsum(w)/w.sum()]*N; o=q.uniform(0,N); xs=(X[0]+o)%N; c=np.searchsorted(e,xs,side='right')-1; sel=r[:,0]==k; cid[sel]=c+k*10; dx[sel]=np.minimum(xs-e[c],e[c+1]-xs)
    fy=Y-r*bh; d=np.minimum(dx,np.minimum(fy,bh-fy))+tn(5,62)*.9; j=ss(1.2,4.6,d); rb=q.random(80)[cid]; fac=1-np.exp(-np.maximum(d,0)/11.); h=j*1.6+fac*1.1+fac*fbm(26,5,63,.62)*.95+tn(1.1,64)*.10; put(4,h,.66,np.where(j>.5,(.80+.40*rb)*(1+.10*fbm(18,4,65)+.035*tn(1.1,66)),1.)*(1+.05*fbm(80,3,67)),1-j)
    # 5 concrete with form lines, pores and stains
    ln=np.minimum(Y%(N/4),N/4-Y%(N/4)); lx=np.minimum(X%(N/2),N/2-X%(N/2)); fl=np.maximum(ss(2.2,.4,ln),ss(2.,.4,lx)*.7); po=ss(2.7,3.6,tn(1.5,71)); st=gf(R(72).standard_normal((N,N)).astype(np.float32),(120,4.5),mode='wrap'); st/=st.std(); cr=cracks(73,.022,.6)
    put(5,fbm(50,5,74)*.5+tn(1.2,75)*.13-po*1.3-fl*.5-cr,.55,(1+.10*fbm(70,5,76)+.03*tn(1.,77))*(1-.35*po)*(1-.14*fl)*(1-.4*cr)*(1-.09*np.clip(st,0,3)),ss(.7,3.2,st+fbm((60,14),4,78)*.7)*.55)
    # 6 painted planks
    pw=N/8; c=np.floor(X/pw).astype(int); fx=X-c*pw; gap=ss(2.6,.8,np.minimum(fx,pw-fx)); G=gf(R(81).standard_normal((N,N)).astype(np.float32),(70,1.1),mode='wrap'); G/=G.std(); g2=np.zeros((N,N),np.float32)
    for k in range(8): sel=c==k; g2[sel]=np.roll(G,int(R(82+k).integers(N)),0)[sel]
    w_=fbm((44,9),5,83)+.45*g2*.6+ss(7,1.5,np.minimum(fx,pw-fx))*.8; m=ss(1.15,1.45,w_); rb=R(84).random(8)[c%8]; put(6,-gap*2.2+g2*.20-m*.45+tn(1,85)*.05,.70,(.90+.20*rb)*(1+.06*g2+.05*fbm(50,4,86))*(1-.62*gap),m*(1-gap))
    # 7 rolling shutter
    pt=N/14; a=(Y%pt)/pt; prof=np.maximum(np.sin(np.clip(a/.78,0,1)*np.pi),0)**.6-ss(.80,.88,a)*.5*ss(1.,.94,a); den=gf(R(91).standard_normal((N,N)).astype(np.float32),26,mode='wrap'); den/=den.std(); m=ss(1.55,1.95,fbm(30,6,92,.65)+.5*ss(.7,.9,a)); put(7,prof*3.6+den*1.0+tn(1.,93)*.04-m*.15,.62,(1+.05*fbm(60,4,94))*(1-.50*ss(.74,.84,a)*ss(1.,.93,a))*(1+.02*tn(1,95)),m)
    # 8 Mangalore roof tiles
    cw,rh=N/8,N/5; r=np.floor(Y/rh).astype(int); fy=(Y-r*rh)/rh; c=np.floor(X/cw).astype(int); fx=(X-c*cw)/cw; prof=np.abs(np.sin(fx*np.pi))**.8; lip=ss(.0,.06,fy)*ss(1.0,.965,fy); rb=R(101).random(400)[c*7+r]; h=prof*5.0+(fy)*3.2+tn(1.6,102)*.15; put(8,h,.60,(.72+.56*rb)*(1+.10*fbm(16,4,103))*(.55+.45*lip)*(.72+.28*ss(.0,.35,fx)*ss(1.,.65,fx)),ss(.55,1.5,fbm(34,5,104)+(.6-prof)*.5))
    # 9 woven cloth with soft folds
    rd=lambda f,k:1-np.sqrt(f*f+k); fo=rd(fbm((74,34),2,111,.4),.10); f3=rd(fbm((30,46),2,112,.4),.16); wv=(np.sin(X*np.pi*.5)*.5+np.sin(Y*np.pi*.5)*.5); th=gf(R(113).standard_normal((N,N)).astype(np.float32),(9,.6),mode='wrap'); tv=gf(R(114).standard_normal((N,N)).astype(np.float32),(.6,9),mode='wrap'); t_=th/th.std()+tv/tv.std()
    put(9,fo*3.4+f3*1.5+t_*.05+wv*.05,.60,1+.05*(gf(fo,3)-.4)+.020*t_,0*X)
    # 10 crumpled tarpaulin
    h=np.zeros((N,N),np.float32); q=R(121)
    for i in range(26): k=q.integers(-3,4,2); k=k if k.any() else np.array([1,2]); ph=q.uniform(0,1); t=(k[0]*X+k[1]*Y)/N+ph+tn(40,130+i)*.05; h+=np.abs((t%1)-.5)*q.uniform(.5,1.4)*3.2/np.hypot(*k)
    h+=fbm(18,4,122)*.25; lap=cv2.Laplacian(h.astype(np.float32),cv2.CV_32F,ksize=5); cre=ss(.6,3.0,np.abs(lap)/np.std(lap)); put(10,h,.75,(1+.04*fbm(50,4,123))*(1+.22*cre)*(1+.015*np.sign(np.sin(X*np.pi/3)*np.sin(Y*np.pi/3))),ss(1.2,2.6,fbm(50,5,124))*.7)
    # 11 car paint: almost flat, road dust and a few swirls
    put(11,fbm(9,3,131)*.030,.5,1+.018*fbm(60,4,132),ss(.2,2.4,fbm(70,6,133,.62))*.55+ss(2.6,3.4,tn(1.3,134))*.25)
    # 12 kitchen steel: turned lines, dings
    tl=gf(R(141).standard_normal((N,N)).astype(np.float32),(.55,40),mode='wrap'); tl/=tl.std(); dg=np.zeros((N,N),np.float32); q=R(142)
    for i in range(34): x,y,s_=q.uniform(0,N),q.uniform(0,N),q.uniform(5,17); ddx=np.minimum(np.abs(X-x),N-np.abs(X-x)); ddy=np.minimum(np.abs(Y-y),N-np.abs(Y-y)); dg-=np.exp(-(ddx**2+ddy**2)/(2*s_*s_))*q.uniform(.2,.9)
    put(12,dg*2.4+fbm(60,2,143)*1.2+tl*.030,.62,1+.035*tl+.03*fbm(40,4,144),ss(.5,2.2,fbm(44,5,145))*.6)
    # 13 bark
    b=fbm((60,8),5,151,.6); h=1-np.abs(b); d1,d2,_=cells(120,152); put(13,h*3.2+tn(1.3,153)*.25,.75,(.72+.40*h)*(1+.10*fbm(30,4,154)),ss(1.0,1.9,fbm(30,5,155)))
    # 14 interlocking pavers, 2 m tile: mask = red bricks among grey
    nx,ny=8,16; bw,bh=N/nx,N/ny; r=np.floor(Y/bh).astype(int); x=X+(r%2)*bw/2; c=np.floor(x/bw).astype(int)%nx; fx=x%bw; fy=Y-r*bh; d=np.minimum(np.minimum(fx,bw-fx),np.minimum(fy,bh-fy))+tn(3,161)*.35; j=ss(.5,2.6,d); bev=ss(.5,6.5,d); rb=R(162).random(400)[c*17+r]; tilt=(R(163).random(400)[c*17+r]-.5)*(fx/bw-.5)*1.2; red=(R(164).random(400)[c*17+r]<.62)*1.
    put(14,bev*2.4+(rb-.5)*1.0+tilt+tn(1.2,165)*.16*j,.62,(.74+.44*rb)*(1+.07*fbm(26,4,166)+.05*tn(1.1,167))*(.40+.60*j),red*j)
    # 15 asphalt: stone chips in binder, 1 m tile
    d1,d2,i1=cells(5200,171); e=ss(.4,2.0,d2-d1); rb=R(172).random(5200)[i1]; rc=R(173).random(5200)[i1]; top=ss(.18,.62,rc); h=e*(.5+1.1*top)+tn(.8,174)*.10+fbm(50,3,175)*.4; put(15,h,.62,(.52+.55*e*(.35+.65*top)*(.55+.95*rb)+.10*tn(.8,176)*.5)*(1+.05*fbm(60,3,177)),top*e*ss(.62,.95,rb))
    A=np.zeros((2048,2048,3),np.uint8); B=np.zeros((2048,2048),np.uint8)
    for i,(nx_,ny_,l,m) in enumerate(L): y,x=(i//4)*N,(i%4)*N; A[y:y+N,x:x+N]=np.dstack([u8(nx_*.5+.5),u8(ny_*.5+.5),u8(l)]); B[y:y+N,x:x+N]=u8(m)
    cv2.imwrite(O+'surf_a.jpg',A[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,86,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111]); cv2.imwrite(O+'surf_b.jpg',B,[cv2.IMWRITE_JPEG_QUALITY,80])
    import os; print([os.path.getsize(O+f)//1024 for f in('surf_a.jpg','surf_b.jpg')],'KB')
    if len(sys.argv)>1: # lit preview
        COL=dict(zip(range(16),[(200,150,120),(120,165,155),(110,150,170),(150,75,55),(175,140,100),(165,160,150),(80,130,120),(95,110,125),(165,80,55),(235,232,225),(40,100,180),(150,25,30),(200,205,212),(110,90,72),(150,145,135),(95,95,97)])); UN={1:(170,160,145),2:(165,150,130),3:(170,160,148),4:(95,80,65),5:(120,80,50),6:(135,115,95),7:(120,70,45),8:(50,52,44),10:(110,95,80),11:(150,135,115),12:(150,150,150),13:(130,135,110),14:(155,85,65),15:(175,170,165)}; P=np.zeros((2048,2048,3)); l=np.array([-.45,.62,.64]); l/=np.linalg.norm(l)
        for i,(a,b,lu,m) in enumerate(L): nz=np.sqrt(np.clip(1-a*a-b*b,0,1)); c=(np.array(COL[i])/255.)**2.2*(lu*2)[...,None]; un=(np.array(UN.get(i,COL[i]))/255.)**2.2*(lu*2)[...,None]; c=c+(un-c)*m[...,None]; s=np.clip(a*l[0]+b*l[1]+nz*l[2],0,1)[...,None]*1.25+.22; y,x=(i//4)*N,(i%4)*N; P[y:y+N,x:x+N]=np.clip(c*s,0,1)**(1/2.2)
        cv2.imwrite(sys.argv[1],u8(P)[...,::-1])
