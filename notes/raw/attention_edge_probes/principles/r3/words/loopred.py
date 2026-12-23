"""Seed-count headroom for reducing one long loop to masters with the two-matrix-model loop equations (g=h=1).
Products of two nontrivial shorter loops are treated as known sources. Arms: all seeds (Laporta), rows used by ordered elimination,
hand rule (seeds reached from the target by equation adjacency, breadth first, until it reduces), L1-minimal support (HiGHS)."""
import numpy as np, itertools, time
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, bmat
from boot import can, odd
T0=time.time();rng=np.random.default_rng(0)
def eqs(LM):
    seeds={}
    for n in range(1,LM-2,2):
        for p in itertools.product('AB',repeat=n):
            w=''.join(p)
            if w.count('A')%2==0 or w.count('B')%2 or w[::-1] in seeds: continue
            r={}
            def add(u,c):
                k=can(u);r[k]=r.get(k,0)+c
            add(w+'A',1);add(w+'AAA',1);add(w+'BAB',-2);add(w+'ABB',1);add(w+'BBA',1)
            for i,ch in enumerate(w):
                if ch=='A' and not odd(w[:i]) and (i==0 or i==len(w)-1): add(w[i+1:] if i==0 else w[:i],-1)
            seeds[w]={k:v for k,v in r.items() if v}
    return seeds
for LM in (8,10,12):
    E=eqs(LM);S=list(E);mom=sorted({k for r in E.values() for k in r},key=lambda w:(-len(w),w));ix={m:i for i,m in enumerate(mom)}
    A=np.zeros((len(S),len(mom)))
    for i,s in enumerate(S):
        for k,v in E[s].items(): A[i,ix[k]]=v
    # masters by column elimination, longest first
    B=A.copy();piv=[];r0=0
    for c in range(len(mom)):
        if r0>=len(B): break
        k=r0+np.argmax(abs(B[r0:,c]))
        if abs(B[k,c])<1e-8: continue
        B[[r0,k]]=B[[k,r0]];B[r0]/=B[r0,c];m=np.arange(len(B))!=r0;B[m]-=np.outer(B[m,c],B[r0]);piv.append(c);r0+=1
    print('LM',LM,'seeds',len(S),'loops',len(mom),'rank',r0,'masters',[mom[c] for c in range(len(mom)) if c not in piv][:12],'%.0fs'%(time.time()-T0),flush=True)
    top=[c for c in piv if len(mom[c])==LM];tg=rng.permutation(top)[:5]
    AP=A[:,piv]
    for c in tg:
        b=np.zeros(len(piv));b[piv.index(c)]=1
        def ok(rows):
            y,res,_,_=np.linalg.lstsq(AP[rows].T,b,rcond=None);return abs(AP[rows].T@y-b).max()<1e-7
        # hand rule: grow by adjacency from the target
        need={mom[c]};rows=[];sizes=0
        while True:
            new=[i for i,s in enumerate(S) if i not in rows and any(k in need for k in E[s])]
            rows+=new;sizes+=1;need|={k for i in new for k in E[S[i]]}
            if ok(rows) or not new: break
        q=linprog(np.ones(2*len(S)),A_eq=np.hstack([AP.T,-AP.T]),b_eq=b,bounds=(0,None),method='highs')
        y=q.x[:len(S)]-q.x[len(S):] if q.status==0 else np.zeros(len(S));sup=[S[i] for i in np.where(abs(y)>1e-7)[0]]
        lens=np.bincount([len(s) for s in sup],minlength=LM)
        print('  ',mom[c],'all',len(S),'| adjacency depth %d: %d'%(sizes,len(rows)),'| L1 support',len(sup),'by seed length',{i:int(v) for i,v in enumerate(lens) if v},'%.0fs'%(time.time()-T0),flush=True)
        if time.time()-T0>50: raise SystemExit
