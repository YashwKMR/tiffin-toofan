# How much each point of a person follows leg, shin, arm and forearm, so the page can make them walk. Writes walk.pkl
import pickle, numpy as np, sys
from people import *
def group(*ks,sd): return [BN.index(b) for b in BN if b.endswith('.'+sd) and b.startswith(ks)]
def weights(n):
    a=CAST[n]; sex=a.get('sex','male'); h=Human(sex=sex,**{**dict(height=1.67 if sex=='male' else 1.57,old=.12),**a.get('look',{})}); V=stand(h,a['kind']); body=np.unique(tris(F['body'])); p,grip=pickle.load(open(f'p_{n}.pkl','rb')); d,i=cKDTree(V[body]).query(p['v'],k=6); w=1/(d+.004)**2; w/=w.sum(1,keepdims=True); W=(WM[body][i]*w[...,None]).sum(1)
    g=lambda sd,*k:W[:,group(*k,sd=sd)].sum(1); leg={s:g(s,'upperleg','lowerleg','foot','toe') for s in 'LR'}; shin={s:g(s,'lowerleg','foot','toe') for s in 'LR'}; arm={s:g(s,'upperarm','lowerarm','wrist','finger','metacarpal') for s in 'LR'}; fore={s:g(s,'lowerarm','wrist','finger','metacarpal') for s in 'LR'}
    if a['kind'] in('phone','brolly','offer'): arm['R'][:]=0; fore['R'][:]=0 # that hand is busy
    y=p['v'][:,1]; cloth=p['m'][:,0]>.86; skirt=a['low']=='sari' if 'low' in a else False; L=leg['L']-leg['R']; long=a['top'] in('kurta','kameez'); damp=np.ones(len(y))
    if long: damp=np.where(cloth&(y>.45),.62,1.)  # the shirt tail follows the thighs only loosely
    if skirt: damp=np.where(p['m'][:,0]>.65,.55,1.)
    L=L*damp; S=(np.where(L<0,shin['R'],shin['L']))*np.where(skirt,.35,1.); A=arm['L']-arm['R']; FA=np.where(A<0,fore['R'],fore['L']); c=lambda x:np.round(np.clip(np.abs(x),0,1)*127); out=np.stack([c(L)+128*(L<0),np.clip(S,0,1)*255,c(A)+128*(A<0),np.clip(FA,0,1)*255],1).astype(np.uint8)
    J=[h.at(b+'.'+s) for b in('upperleg01','lowerleg01','upperarm01','lowerarm01') for s in 'LR']; print(n,len(y),'legs',round(float((np.abs(L)>.5).mean()),2),'arms',round(float((np.abs(A)>.5).mean()),2),np.round(J[0],2),np.round(J[2],2),np.round(J[4],2),flush=True); return out,[round(float(x),4) for j in J for x in(*j,0)]
if __name__=='__main__': pickle.dump({n:weights(n) for n in('walk0','walk1','walk2','walk3','walk4','fan0','fan1','mate')},open('walk.pkl','wb'))
