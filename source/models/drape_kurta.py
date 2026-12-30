from dress import *; from view import view; from PIL import Image; import time
h=Human(**RIDER)
def ride(arm,t=1,up=.0):
    import human; v=riding(h,arm,t=t); return v
g=Tunic(h,neck=1.468,hem=.585); print('kurta',len(g.S.indptr)-1,'verts',len(g.q),'quads')
P={a:riding(h,a) for a in ('ride','sip','back','fwd')}
fr=[h.v]+[riding(h,'ride',t=max(.001,i/44)) for i in range(1,45)]+[P['ride']]*36; marks=[len(fr)]
for a,b,m,s in (('ride','sip',18,22),('sip','back',18,16),('back','fwd',12,14)): fr+=[P[a]+(P[b]-P[a])*(i/m) for i in range(1,m+1)]+[P[b]]*s; marks.append(len(fr))
fr=[fatten(h,v) for v in fr]; sad=[]
for i in range(len(fr)): p,tq=boxmesh([0,.885-max(0,(44-i)/20)*.4,.25],[.19,.1,.27]); sad.append(p)
t0=time.time(); K=drape(g,fr,extra=[(sad,tq)],want=marks,wind=2.4,shrink=-.045,bend=.35); print('drape s',round(time.time()-t0,1),marks); np.savez('kurta2.npz',q0=g.q0,rest=g.on(h.v),**{a:k for a,k in zip(P,K)},t=g.t,q=g.q)
