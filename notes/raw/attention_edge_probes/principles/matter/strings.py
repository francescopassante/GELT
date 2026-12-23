# is the partner of a charge written in the electric strings? zero-parameter "string-pair product" vs exact GS, fermions on a Z2 ladder
import numpy as np, scipy.sparse.linalg as sla, sys
from probe import ladder
L=4;S=8
s=lambda x,y:2*(x%L)+y
ed=[(s(x,y),s(x+1,y)) for x in range(L) for y in (0,1)]+[(s(x,0),s(x,1)) for x in range(L)]
def full(F):   # recover link bits from site features: right leg per site, rung
    return np.concatenate([F[:,:,1],F[:,0::2,3]],1)
def gs(N,h,J):
    H,F,off,pos,_=ladder(L,N,h,J);w,v=sla.eigsh(H,k=2,which='SA');i=np.argsort(w);w=w[i];return H,F,full(F),pos,w,v[:,i[0]]
def comps(e):
    p=list(range(S))
    def f(a):
        while p[a]!=a:a=p[a]
        return a
    for l in np.nonzero(e)[0]:
        a,b=map(f,ed[l]);p[a]=b
    return [f(a) for a in range(S)]
for J in (0.,1.):
  for h in (.05,.1,.2,.3,.5,1.,2.):
    H2,F2,e2,p2,w2,v2=gs(2,h,J);tab={tuple(e):v for e,v in zip(e2,v2)}
    H,F,e,pos,w,v=gs(4,h,J)
    orb=None
    ok=np.zeros(len(v),bool);tr=np.zeros(len(v));sm=np.zeros(len(v));ln=0.;nl=0.
    for i in range(len(v)):
        c=comps(e[i]);ch=list(pos[i]);g={}
        for q in ch:g.setdefault(c[q],[]).append(q)
        sm[i]=e[i].sum()
        if len(g)!=2 or any(len(z)!=2 for z in g.values()):continue
        amp=1.;order=[]
        for r,z in g.items():
            m=np.array([e[i][l] if c[ed[l][0]]==r else 0 for l in range(len(ed))]);amp*=tab[tuple(m)];order+=sorted(z)
        # loops without charges -> not covered
        if sum(e[i][l] for l in range(len(ed)) if c[ed[l][0]] not in g):continue
        sg=(-1)**sum(order[a]>order[b] for a in range(4) for b in range(a+1,4))
        ok[i]=True;tr[i]=amp*sg
    P=(v[ok]**2).sum();ov=abs(v@tr)/np.linalg.norm(tr)/np.sqrt(P);a=np.abs(H);  # bosonic comparison
    HB=H.copy();HB.data=np.where(HB.data>0,HB.data,HB.data);Hb=HB.tolil();
    sgn=np.sign((v*tr)[ok].sum());agree=((v[ok]**2)*((v[ok]*tr[ok]*sgn)>0)).sum()/P
    D=np.array(H.diagonal());B=-abs(H-__import__('scipy.sparse',fromlist=['x']).diags(D))+__import__('scipy.sparse',fromlist=['x']).diags(D)
    eb=sla.eigsh(B,k=1,which='SA')[0][0]
    print(f'J={J} h={h}: E_F={w[0]:.4f} E_boson={eb:.4f} <links on>={(v**2*sm).sum():.2f} weight with one partner per string={P:.3f}  overlap there={ov:.4f} sign agreement={agree:.4f}',flush=True)
