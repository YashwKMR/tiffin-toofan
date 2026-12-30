# All sound effects synthesised here; voices are stock synthetic Hindi voices saying original lines.
import numpy as np, soundfile as sf, json
from scipy.signal import butter, sosfilt, resample_poly, fftconvolve
SR=44100; rng=np.random.default_rng(5)
t_=lambda d:np.arange(int(d*SR))/SR
def filt(x,f,kind='band',o=2): return sosfilt(butter(o,f,kind,fs=SR,output='sos'),x)
nz=lambda d:rng.standard_normal(int(d*SR))
def tone(f,d): t=t_(d); return np.sin(2*np.pi*np.cumsum(np.broadcast_to(f(t) if callable(f) else f,t.shape))/SR)
def at(parts,d):
    x=np.zeros(int(d*SR))
    for o,y in parts: i=int(o*SR); n=min(len(y),len(x)-i); x[i:i+n]+=y[:n]
    return x
def bells(fs,d,dec): t=t_(d); return sum(a*np.sin(2*np.pi*f*t+i)*np.exp(-t*dec*(1+.35*i)) for i,(f,a) in enumerate(fs))
def sweep(d,f0,f1,q=.5,n=24):                       # noise with a moving band
    x=nz(d); out=np.zeros_like(x); w=len(x)//n; win=np.hanning(2*w)
    for i in range(n+1):
        c=f0*(f1/f0)**(i/n); y=filt(x,[c*(1-q/2),min(20000,c*(1+q/2))]); a=(i-1)*w; s=max(0,a); e=min(len(x),a+2*w); out[s:e]+=y[s:e]*win[s-a:e-a]
    return out
X={}
t=t_(.3); tr=bells([(2350,1),(3520,.7),(5210,.45)],.3,5)*(.35+.65*(np.sin(2*np.pi*27*t)>-.2)); X['bell']=at([(0,tr),(.36,tr)],.75)
def honk(d): t=t_(d); return np.tanh(sum(filt(2*((f*t)%1)-1,2600,'low') for f in (392,494))*1.2)*np.minimum(1,t/.01)*np.minimum(1,(d-t)/.03)
X['horn']=at([(0,honk(.13)),(.2,honk(.26))],.48)
cl=lambda p:bells([(523*p,.8),(1187*p,1),(1876*p,.8),(2411*p,.6),(3302*p,.5),(4720*p,.3)],.5,9)
X['clank']=at([(0,cl(1)),(.1,cl(1.13)*.6),(.18,cl(.94)*.45),(.24,cl(1.2)*.3),(.29,cl(1.05)*.22),(0,filt(nz(.08),[800,5000])*np.exp(-t_(.08)*60))],.75)
t=t_(.5); X['punch']=np.tanh((tone(lambda t:48+170*np.exp(-t*22),.5)*np.exp(-t*9)*1.6+filt(nz(.5),[300,2600])*np.exp(-t*16)*1.6+filt(nz(.5),3000,'high')*np.exp(-t*9)*.25)*1.3)
t=t_(.5); X['slurp']=at([(0,sweep(.5,900,4200)*(.55+.45*np.sin(2*np.pi*23*t))*np.minimum(1,t/.08)*np.minimum(1,(.5-t)/.04)*3),(.55,tone(lambda t:330-170*np.clip(t/.09,0,1),.12)*np.exp(-t_(.12)*22)*.9)],.7)
t=t_(1.); X['whoosh']=sweep(1.,300,5200,.8)*np.sin(np.pi*np.clip(t,0,1))**1.3*2.6+tone(lambda t:220*2**(t*1.6),1.)*np.sin(np.pi*t)**2*.35
t=t_(.2); X['throw']=sweep(.2,700,2600,.7)*np.sin(np.pi*t/.2)*3
pop=lambda f:tone(lambda t:f*(1+18*t),.05)*np.exp(-t_(.05)*50)
t=t_(.4); X['splat']=at([(0,sweep(.4,3200,350,1.)*np.exp(-t*11)*5),(0,tone(lambda t:60+140*np.exp(-t*30),.3)*np.exp(-t_(.3)*14)*1.3),(.12,pop(340)*.8),(.19,pop(520)*.6),(.25,pop(420)*.6),(.33,pop(610)*.4)],.5)
bl=lambda f,d=.6,dec=6:bells([(f,1),(f*2.01,.4),(f*3.02,.2),(f*4.2,.12)],d,dec)
X['ding']=at([(0,bl(1318.5)),(.09,bl(1760)),(.18,bl(2637,.5)*.7),(.26,cl(2.1)*.12)],.85)
t=t_(.5); p=np.cumsum(720*np.exp(-t*2.3)+22*np.sin(2*np.pi*13*t))/SR%1; X['snatch']=filt(2*p-1,[500,2400],'band',1)*np.minimum(1,t/.01)*np.minimum(1,(.5-t)/.1)*1.6
t=t_(1.15); f=118+44*np.sin(np.pi*np.clip(t/1.15,0,1))**.8+3*np.sin(2*np.pi*6*t); p=np.cumsum(f)/SR%1; s=2*p-1; op=np.clip(t/.3,0,1)
X['moo']=(filt(s,[230,420],'band',1)*1.6+filt(s,[600,1000],'band',1)*op*.9+filt(s,[2000,2700],'band',1)*op*.18)*np.minimum(1,t/.12)*np.minimum(1,(1.15-t)/.3)
X['clink']=bells([(2093,1),(3350,.7),(5410,.4)],.3,14)
X['gate']=at([(0,bl(880,1.,3.6)),(.2,bl(1108.7,1.,3.6)),(.4,bl(1318.5,1.,3.6))],1.4)
X['toll']=bells([(330,1),(661,.6),(786,.5),(990,.35),(1330,.3),(1980,.15)],1.3,2.6)
irt=t_(.5); ir=filt(nz(.5),[300,5000])*np.exp(-irt*9); ir/=np.sqrt((ir**2).sum())
def voice(n,low=1.,wet=.12):
    a,sr=sf.read(f'voice/{n}.wav'); a=resample_poly(a,int(round(147*100/low)),80*100) if low!=1 else resample_poly(a,147,80)
    a=filt(a,90,'high'); r=fftconvolve(a,ir)[:len(a)+int(.25*SR)]; r[:len(a)]+=a/max(wet,1e-6)*1.; return r*wet
for n in ('paan','paan2'): X[n]=voice(n,.88,.22)                       # slowed a touch for a mock-advert narrator
for n in ('thoo','chai','dabba','waah','bhook','khana','arre','ekbaj'): X[n]=voice(n)
G=int(.12*SR); out=[np.zeros(G)]; pos=G; off={}
LV=dict(bell=.5,horn=.5,clank=.7,punch=1,slurp=.8,whoosh=.7,throw=.45,splat=.95,ding=.6,snatch=.6,moo=.8,clink=.5,gate=.55,toll=.7,paan=1,paan2=1,thoo=.95,chai=.95,dabba=.95,waah=.95,bhook=.85,khana=.85,arre=.95,ekbaj=.9)
for n,x in X.items():
    x=x/np.abs(x).max(); 
    if n in ('paan','paan2','thoo','chai','dabba','waah','bhook','khana','arre','ekbaj'): x=np.tanh(x*2.2)/np.tanh(2.2)      # louder speech
    x=x*LV[n]*.92; x[-400:]*=np.linspace(1,0,400); off[n]=[round(pos/SR,3),round(len(x)/SR,3)]; out+=[x,np.zeros(G)]; pos+=len(x)+G
y=np.concatenate(out); sf.write('sfx.wav',y,SR); json.dump(off,open('sfx.json','w'),separators=(',',':')); print(len(y)/SR,'s'); print(json.dumps(off,separators=(',',':')))
print({n:round(20*np.log10(np.sqrt((y[int(a*SR):int((a+d)*SR)]**2).mean())),1) for n,(a,d) in off.items()})
