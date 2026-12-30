# Original 90s-filmi-style loop: 24 bars, 120 BPM, A minor. Melody, arrangement and sounds all made here.
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, lfilter
SR=44100; B=.5; BARS=24; L=int(BARS*4*B*SR); T=4*SR
rng=np.random.default_rng(11)
hz=lambda m:440*2**((m-69)/12)
N={'C':0,'C#':1,'D':2,'D#':3,'E':4,'F':5,'F#':6,'G':7,'G#':8,'A':9,'A#':10,'B':11}
midi=lambda s:N[s[:-1]]+12*(int(s[-1])+1)
def filt(x,f,kind,o=2): return sosfilt(butter(o,f,kind,fs=SR,output='sos'),x)
def seq(txt,bar):
    t=bar*4.; out=[]
    for tok in txt.replace('|',' ').split():
        n,d=tok.split(':'); d=float(d)
        if n!='-': out.append((t,d,midi(n)))
        t+=d
    return out
class Bus:
    def __init__(s): s.b=np.zeros((2,L+T))
    def add(s,x,beat,g=1.,pan=0.):
        i=int(beat*B*SR); x=np.atleast_2d(x); n=min(x.shape[1],L+T-i)
        a=(pan+1)*np.pi/4; g2=(np.cos(a)*1.414*g,np.sin(a)*1.414*g)
        for c in (0,1): s.b[c,i:i+n]+=x[min(c,x.shape[0]-1),:n]*g2[c]
    def fold(s): y=s.b[:,:L].copy(); y[:,:T]+=s.b[:,L:]; return y
tt=lambda d:np.arange(int(d*SR))/SR
# ---- plucked strings (additive) ----
cache={}
def pluck(m,dur=.9,bright=1.,beta=.13):
    k=(m,dur,bright)
    if k not in cache:
        t=tt(dur); x=np.zeros_like(t); f=hz(m)
        for h in range(1,17):
            fh=f*h*np.sqrt(1+.00035*h*h)
            if fh>12000: break
            a=np.sin(np.pi*h*beta)/h**(1.15/bright)*np.exp(-t*(2.6+1.1*h*h**.35/bright))
            for det in (-3,4): x+=a*np.sin(2*np.pi*fh*2**(det/1200)*t+h)
        x+=filt(rng.standard_normal(len(t)),[1800,6000],'band')*np.exp(-t*260)*.25
        cache[k]=x*np.minimum(1,t/.0015)*np.minimum(1,(dur-t)/.03)/3
    return cache[k]
def mandolin(bus,notes,g,pan=0,trem=True,up=0,bright=1.1):
    for t,d,m in notes:
        if trem and d>=1:                       # 90s mandolin tremolo on the long notes
            n=int(round(d*6)); 
            for i in range(n):
                e=.62+.38*np.sin(np.pi*min(1,(i+1)/n*1.1)); bus.add(pluck(m+up,.5,bright),t+i/6,g*e*(1 if i%2==0 else .72),pan)
        else: bus.add(pluck(m+up,.9,bright),t,g,pan)
# ---- sustained leads ----
def glide(notes,meend=.07):
    t0=notes[0][0]; end=max(t+d for t,d,_ in notes)+.6; n=int((end-t0)*B*SR); f=np.zeros(n); a=np.zeros(n); vib=np.zeros(n); prev=None
    for t,d,m in notes:
        i=int((t-t0)*B*SR); j=min(n,int((t-t0+d)*B*SR)); k=np.arange(j-i)/SR; tgt=float(m)
        p=np.full(j-i,tgt)
        if prev is not None and abs(prev-m)<=7: p=tgt+(prev-tgt)*np.exp(-k/(meend*.45))
        f[i:]=tgt; f[i:j]=p; dur=(j-i)/SR
        env=np.minimum(1,k/.035)*np.minimum(1,(dur-k)/.05+.25)*(1-.18*np.exp(-k*6)); a[i:j]=env
        vib[i:j]=np.clip((k-.18)/.25,0,1); prev=m
    a=lfilter([.004],[1,-.996],a); return t0,f,a,vib
def flute(bus,notes,g,pan=0):
    t0,f,a,v=glide(notes); t=np.arange(len(f))/SR
    fr=hz(f+v*.22*np.sin(2*np.pi*5.3*t)); ph=2*np.pi*np.cumsum(fr)/SR
    x=np.sin(ph)+.3*np.sin(2*ph+.4)+.1*np.sin(3*ph)+.04*np.sin(4*ph)
    br=filt(rng.standard_normal(len(f)),[900,4200],'band')*.22
    bus.add((x+br)*a*(1+.06*np.sin(2*np.pi*5.3*t)*v),t0,g,pan)
def reed(bus,notes,g,pan=0):
    t0,f,a,v=glide(notes,.04); t=np.arange(len(f))/SR
    fr=hz(f+v*.25*np.sin(2*np.pi*6*t)); x=0
    for det in (-5,6): p=np.cumsum(fr*2**(det/1200))/SR%1; x=x+(2*p-1)
    x=filt(x,[850,1500],'band',1)*1.1+filt(x,[2300,3400],'band',1)*.7+filt(x,700,'low',1)*.35
    bus.add(filt(x,5200,'low')*a,t0,g,pan)
def strings(bus,notes,t,d,g,att=.09,rel=.22,cut=2700):
    n=int((d*B+rel)*SR); k=np.arange(n)/SR; e=np.minimum(1,k/att)*np.minimum(1,np.maximum(0,(d*B+rel-k)/rel)); st=np.zeros((2,n))
    for m in notes:
        for c in (0,1):
            for det in (-9,0,8): p=(hz(m)*2**((det+(3 if c else -3))/1200)*k+rng.random())%1; st[c]+=2*p-1
    bus.add(filt(st,cut,'low')*e/len(notes)/3,t,g)
def bassnote(m,d):
    t=tt(d*B+.05); f=hz(m); x=sum(np.sin(2*np.pi*f*h*t)/h**.9*np.exp(-t*(1.6+1.3*h)) for h in range(1,9))
    return np.tanh(x*1.5)*np.minimum(1,t/.004)*np.minimum(1,(t[-1]-t)/.04)
# ---- drums ----
def tone(f,d,dec): t=tt(d); return np.sin(2*np.pi*np.cumsum(np.broadcast_to(f(t) if callable(f) else f,t.shape))/SR)*np.exp(-t*dec)
def nz(d,band,dec,kind='band'): t=tt(d); return filt(rng.standard_normal(len(t)),band,kind)*np.exp(-t*dec)
def ge(up=False):
    fr=(lambda t:78+58*np.clip(t/.17,0,1)**1.5) if up else (lambda t:74+46*np.exp(-t*38))
    x=tone(fr,.42,7.5)+.42*tone(lambda t:2*fr(t),.42,10)+.22*tone(lambda t:3*fr(t),.42,14); y=nz(.42,1400,130,'low')*.5
    return np.tanh((x+y)*1.3)*.8
def na(p=1.): return sum(a*tone(392*p*r,.3,d) for r,a,d in ((1,.8,17),(1.5,.55,20),(2.02,.5,24),(2.53,.25,32),(3.1,.2,40)))+nz(.3,[1800,7000],190)*.7
def ti(): return tone(560,.12,70)*.6+nz(.12,[900,3600],85)*.8
def ka(): return nz(.16,700,45,'low')*1.4+nz(.16,[700,2200],80)*.5
def clap():
    x=np.zeros(int(.34*SR)); b=nz(.3,[950,3200],17)
    for o,g in ((0,.5),(.011,.6),(.023,1)): i=int(o*SR); x[i:i+len(b)]+=b*g
    return x
kick=np.tanh((tone(lambda t:48+95*np.exp(-t*32),.3,11)+nz(.3,2500,300,'low')*.35)*1.4)
ting=sum(a*tone(f,.55,d) for f,a,d in ((2870,.5,8),(4160,.5,9),(5710,.35,12),(7420,.2,16)))
S={'D':lambda:np.pad(ge(),(0,0))*.95+np.pad(na(),(0,int(.42*SR)-int(.3*SR)))*.55,'d':lambda:ge(),'g':lambda:ge(True),'n':lambda:na(1+.008*rng.standard_normal()),'t':ti,'k':ka}
SW=.035  # swing on the off 16ths, in beats
def dholak(bus,bar,pat,g=1.):
    for i,c in enumerate(pat.replace(' ','')):
        if c=='.': continue
        soft=c.islower() and i%4!=0; v=(.62 if soft else 1)*(1+.08*rng.standard_normal())
        bus.add(S[c](),bar*4+i*.25+(SW if i%2 else 0),g*v,{'D':-.05,'d':-.1,'g':-.12}.get(c,.18))
groove=['D.tn n.gt D.tn n.gt','D.tn n.gt d.tn nng.','Dttn n.gt D.tn ntgt']
fill=['nntn ntnn g.nn Dnnn','D.n. D.n. Dnnn gnnn']
lead,pad,dr,bs,flt=Bus(),Bus(),Bus(),Bus(),Bus()
CH={'Am':(45,[57,64,69,72]),'F':(41,[53,60,69,72]),'G':(43,[55,62,67,71]),'Dm':(38,[50,62,65,69]),'E':(40,[52,59,64,68]),'Em':(40,[52,59,64,67])}
prog='Am Am F G Am Dm E Am F G Em Am F G E E Am G F E Am G F/E Am'.split()
A=seq('''A4:.5 C5:.5 E5:1 E5:.5 F5:.5 E5:.5 D5:.5 | C5:.5 D5:.5 E5:1 A4:1.5 -:.5
 A4:.5 C5:.5 F5:1 F5:.5 G5:.5 F5:.5 E5:.5 | D5:.5 E5:.5 D5:1 B4:1.5 -:.5
 A4:.5 C5:.5 E5:1 A5:.5 G5:.5 F5:.5 E5:.5 | F5:.5 E5:.5 D5:1 F5:1.5 -:.5
 E5:.5 D5:.5 C5:.5 B4:.5 G#4:.5 B4:.5 D5:.5 C5:.5 | A4:2 -:2''',0)
F=seq('''A5:2 G5:.5 F5:.5 G5:1 | G5:1.5 F5:.5 E5:1 D5:1 | E5:2 D5:.5 B4:.5 D5:1 | C5:3 -:1
 A5:1.5 B5:.5 C6:1 B5:.5 A5:.5 | B5:1.5 A5:.5 G5:1 D5:1 | E5:1 G#5:1 B5:1 D6:1 | C6:.5 B5:.5 A5:.5 G#5:.5 F5:.5 E5:.5 D5:.5 B4:.5''',8)
C=seq('''E5:.25 E5:.25 D5:.25 E5:.25 C5:.5 A4:.5 -:.5 A4:.5 C5:.5 D5:.5 | D5:.25 D5:.25 C5:.25 D5:.25 B4:.5 G4:.5 -:.5 G4:.5 B4:.5 C5:.5
 C5:.25 C5:.25 B4:.25 C5:.25 A4:.5 F4:.5 -:.5 F4:.5 A4:.5 B4:.5 | B4:.25 B4:.25 A4:.25 B4:.25 G#4:.5 E4:.5 -:1 E4:.25 G#4:.25 B4:.25 D5:.25
 E5:.25 E5:.25 D5:.25 E5:.25 C5:.5 A4:.5 -:.5 A5:.5 G5:.5 E5:.5 | D5:.25 D5:.25 C5:.25 D5:.25 B4:.5 G4:.5 -:.5 G5:.5 F5:.5 D5:.5
 C5:.5 A4:.5 F5:.5 E5:.5 D5:.5 B4:.5 G#4:.5 B4:.5 | A4:1 E5:.5 A5:.5 -:2''',16)
mandolin(lead,A,.82,-.1); mandolin(lead,A,.2,.4,trem=False,up=12,bright=1.5)
flute(flt,F,.34,.08); mandolin(lead,F[:-8],.10,-.45,trem=False,bright=.9)
reed(lead,C,.5,.05); mandolin(lead,C,.36,-.3,trem=False)
for bar in range(16,24):                                   # one-string drone riff under the reed
    for i,c in enumerate('a.aga.e.a.aga.e.'):
        if c!='.': lead.add(pluck({'a':81,'g':79,'e':76}[c],.35,1.6,.08),bar*4+i*.25+(SW if i%2 else 0),.085,.5)
for bar,c in enumerate(prog):
    parts=[(c,0,4)] if '/' not in c else [(c.split('/')[0],0,2),(c.split('/')[1],2,2)]
    for ch,o,d in parts:
        r,v=CH[ch]; t=bar*4+o; sec=0 if bar<8 else 1 if bar<16 else 2
        strings(pad,v,t,d,(.17,.27,.12)[sec])
        if sec==2: strings(pad,[x+12 for x in v[1:]],t+1.5,.4,.3,.01,.1,4200); strings(pad,[x+12 for x in v[1:]],t+2,.4,.3,.01,.1,4200) if d==4 else None
        line=[(0,1,0),(1.5,.5,0),(2,.75,7),(3,.5,12),(3.5,.5,7)] if d==4 else [(0,1,0),(1.5,.5,7)]
        for bt,ln,iv in line: bs.add(bassnote(r+iv if r+iv<54 else r+iv-12,ln),t+bt,.25)
def run(txt,beat,g=.5):                                    # unison string answers
    t=beat
    for n in txt.split(): m=midi(n); strings(pad,[m,m+12],t,.24,g,.012,.07,5200); t+=.25
run('A4 B4 C5 D5',3*4+3); run('E4 F#4 G#4 A4 B4 C5 D5 E5',7*4+2); run('A5 G5 F5 E5 D5 C5 B4 A4',11*4+2,.4); run('E5 F5 G#5 A5',5*4+3,.4)
for bar in range(BARS):
    sec=0 if bar<8 else 1 if bar<16 else 2
    dholak(dr,bar,fill[bar//8%2] if bar%8==7 else (fill[1] if bar in (15,) else groove[bar%3 if bar%4!=3 else 1]),.62)
    for bt in ((0,2) if sec<2 else (0,1,2,3)): dr.add(kick,bar*4+bt,.42)
    for bt in (1,3): dr.add(clap(),bar*4+bt,.5,-.08); dr.add(ting,bar*4+bt+.5,.05,.45)
    for i in range(16): dr.add(nz(.07,6500,70,'high'),bar*4+i*.25+(SW if i%2 else 0),(.15 if i%4==2 else .07)*(1.2 if sec==2 else 1),-.4)
for i,(o,c) in enumerate(((2,'D'),(2.25,'n'),(2.5,'n'),(2.75,'D'),(3,'n'),(3.25,'n'),(3.5,'D'),(3.75,'g'))): dr.add(S[c](),23*4+o,.55,.1) # closing tihai
# ---- space and glue ----
t=tt(1.5); ir=np.stack([filt(filt(rng.standard_normal(len(t)),4800,'low'),220,'high')*np.exp(-t*4.4)*np.minimum(1,t/.012) for _ in (0,1)]); ir/=np.sqrt((ir**2).sum(1,keepdims=True))
def verb(x): return np.fft.irfft(np.fft.rfft(x,axis=1)*np.fft.rfft(ir,L,axis=1),L,axis=1)
st={n:b.fold() for n,b in dict(lead=lead,flute=flt,pad=pad,drums=dr,bass=bs).items()}
mix=sum(st.values())+verb(st['lead'])*.24+verb(st['flute'])*.38+verb(st['pad'])*.3+verb(filt(st['drums'],500,'high'))*.13
mix=filt(np.concatenate([mix[:,-SR:],mix],1),38,'high')[:,SR:]
mix=mix+.75*filt(np.concatenate([mix[:,-SR:],mix],1),2300,'high')[:,SR:]; mix/=np.abs(mix).max(); env=np.sqrt(lfilter([.0006],[1,-.9994],np.concatenate([mix[:,-SR:],mix],1).mean(0)**2)[SR:]); mix=mix/np.maximum(1,(env/.16))**.45
mix=np.tanh(mix*1.9); mix*=.89/np.abs(mix).max()
sf.write('loop.wav',mix.T,SR); P=int(.1*SR); Q=int(.25*SR)
sf.write('music.wav',np.concatenate([mix[:,-P:],mix,mix[:,:Q]],1).T,SR)      # padded so any mp3 offset still loops cleanly
db=lambda x:20*np.log10(np.sqrt((x**2).mean())+1e-9)
print({k:round(db(v),1) for k,v in st.items()},'mix rms',round(db(mix),1),'len',L/SR)
for s in range(3): print('section',s,round(db(mix[:,s*16*SR:(s+1)*16*SR]),1))
X=np.abs(np.fft.rfft(mix.mean(0)))**2; fr=np.fft.rfftfreq(L,1/SR); tot=X.sum()
print({f'{a}-{b}':round(10*np.log10(X[(fr>=a)&(fr<b)].sum()/tot),1) for a,b in ((30,120),(120,300),(300,800),(800,2500),(2500,6000),(6000,16000))})
print('loop seam jump',float(np.abs(mix[:,0]-mix[:,-1]).max()))

d=np.abs(np.diff(mix.mean(0))); print('typical step p99',float(np.percentile(d,99)))
