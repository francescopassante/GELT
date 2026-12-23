# Exact W[C] of 2D large-N lattice YM (heat-kernel action): plaquettes = free unitary Brownian motions of time t.
import numpy as np, random, math, time, sys, pickle
from itertools import product
from functools import lru_cache
sys.setrecursionlimit(10000)
T=0.25
@lru_cache(None)
def w(n):
    n=abs(n)
    if n==0: return 1.0
    return math.exp(-n*T/2)*sum((-T)**k/math.factorial(k)*n**(k-1)*math.comb(n,k+1) for k in range(n))
D=[(1,0),(0,1),(-1,0),(0,-1)]
def red(sy):            # syllables (gen,power): free + cyclic reduction
    st=[]
    for g,p in sy:
        if st and st[-1][0]==g:
            q=st[-1][1]+p; st.pop()
            if q: st.append((g,q))
        elif p: st.append((g,p))
    while len(st)>1 and st[0][0]==st[-1][0]:
        q=st[0][1]+st[-1][1]; g=st[0][0]; st=st[1:-1]
        if q: st.append((g,q))
        # merging may create new adjacency only at the ends; loop handles it
        st=red_lin(st)
    return tuple(st)
def red_lin(sy):
    st=[]
    for g,p in sy:
        if st and st[-1][0]==g:
            q=st[-1][1]+p; st.pop()
            if q: st.append((g,q))
        elif p: st.append((g,p))
    return st
memo={}
class TooBig(Exception): pass
def phi(sy):
    sy=red(sy)
    if not sy: return 1.0
    if len(sy)==1: return w(sy[0][1])
    i=min(range(len(sy)),key=lambda k:sy[k]); sy=sy[i:]+sy[:i]
    if sy in memo: return memo[sy]
    cnt={}
    for g,_ in sy: cnt[g]=cnt.get(g,0)+1
    g=min(cnt,key=lambda k:(cnt[k],k)); m=cnt[g]
    if m>4: raise TooBig
    k=next(i for i,s in enumerate(sy) if s[0]==g); s2=sy[k:]+sy[:k]
    blocks=[];cur=[]
    for s in s2:
        if s[0]==g:
            if cur: blocks.append(tuple(cur)); cur=[]
            blocks.append((s,))
        else: cur.append(s)
    if cur: blocks.append(tuple(cur))
    f=[phi(b) for b in blocks]; K=len(blocks)
    if m==1: r=f[0]*f[1]
    else:
        r=0.0
        for mask in range(1,1<<K):   # 0 = phi(prod (b-f)) by freeness
            c=1.0; rest=[]
            for a in range(K):
                if mask>>a&1: c*=-f[a]
                else: rest.extend(blocks[a])
            r-=c*phi(tuple(rest)) if c else 0.0
    memo[sy]=r; return r
def loop_word(dirs):
    x=y=0; pts=[]
    for d in dirs: pts.append((x,y)); x+=D[d][0]; y+=D[d][1]
    my=min(p[1] for p in pts); s=[]
    for (x,y),d in zip(pts,dirs):
        h=y-my
        if d==0: s+= [((x,j),1) for j in range(1,h+1)]
        elif d==2: s+= [((x-1,j),-1) for j in range(h,0,-1)]
    return tuple(s),pts
def winding(sy):
    c={}
    for g,p in sy: c[g]=c.get(g,0)+p
    h=[0]*5
    for v in c.values():
        if v: h[min(abs(v),5)-1]+=1
    return h
def sample(n,count,rng):
    m=n//2; tab={}; out=set(); 
    while len(out)<count:
        d=rng.randrange(4); wk=[d]
        for _ in range(m-1):
            while True:
                e=rng.randrange(4)
                if e!=(wk[-1]+2)%4: break
            wk.append(e)
        ex=sum(D[a][0] for a in wk); ey=sum(D[a][1] for a in wk)
        for sgn in (1,):
            L=tab.setdefault((-ex,-ey),[])
            if L:
                o=L[rng.randrange(len(L))]
                if o[-1]!=(wk[0]+2)%4 and wk[-1]!=(o[0]+2)%4: out.add(tuple(wk+list(o)))
        L=tab.setdefault((ex,ey),[])
        if len(L)<400: L.append(wk)
        else: L[rng.randrange(400)]=wk
    return list(out)
def label(loops,budget):
    X=[];Y=[];H=[];bad=0;t0=time.time()
    for l in loops:
        if time.time()-t0>budget: break
        s,p=loop_word(l)
        if len(memo)>400000: memo.clear()
        try: y=phi(s)
        except TooBig: bad+=1; continue
        X.append(l);Y.append(y);H.append(winding(red_lin(s)))
    return np.array(X),np.array(Y),np.array(H),bad
if __name__=="__main__":
    rng=random.Random(0)
    # checks: plaquette twice; figure-eight; adjacency; translation/cyclic invariance
    print("w1,w2",w(1),w(2),phi(loop_word([0,1,2,3]*2)[0]))
    a=[0,0,1,2,3,1,2,3]; 
    print("2x1 walk",phi(loop_word(a)[0]), "rect2",phi(loop_word([0,0,1,2,2,3])[0]),w(1)**2)
    dev=0
    for l in sample(14,150,rng):
        try:
            v=[phi(loop_word(z)[0]) for z in (l,l[3:]+l[:3],tuple((d+1)%4 for d in l),tuple((-d)%4 for d in l),tuple((d+2)%4 for d in l[::-1]))]
        except TooBig: continue
        dev=max(dev,max(v)-min(v))
    print("max symmetry violation",dev)
    # finite-N check, N=48
    N=48; r=np.random.default_rng(0)
    def bm():
        U=np.eye(N,dtype=complex)
        for _ in range(12):
            A=(r.normal(size=(N,N))+1j*r.normal(size=(N,N)))/math.sqrt(2*N); h=(A+A.conj().T)/math.sqrt(2)
            e,V=np.linalg.eigh(h); U=U@(V*np.exp(1j*math.sqrt(T/12)*e))@V.conj().T
        return U
    for l in sample(16,4,rng):
        s,_=loop_word(l); est=[]
        for _ in range(12):
            P={}; M=np.eye(N,dtype=complex)
            for g,p in s:
                if g not in P: P[g]=bm()
                M=M@(P[g] if p==1 else P[g].conj().T)
            est.append((np.trace(M)/N).real)
        print("exact %.4f  N=48 %.4f +- %.4f"%(phi(s),np.mean(est),np.std(est)/12**.5),winding(red_lin(s)))
    data={}
    for n,c,b in ((12,6000,5),(14,8000,7),(16,12000,11),(20,2500,8),(24,1500,10)):
        X,Y,H,bad=label(sample(n,c,rng),b); data[n]=(X,Y,H)
        print(n,len(Y),"skipped",bad,"mean %.3f sd %.3f"%(Y.mean(),Y.std()),flush=True)
    pickle.dump(data,open("data.pkl","wb"))
