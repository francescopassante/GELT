# Gate 0 for Z3 baryons: exact ground state of spinless fermions + Z3 links (electric basis), open Lx x Ly lattice, N charges.
# H = -t sum(c^+_x U c_y + h.c.) - J sum(U_p + h.c.) + h sum(1 - delta_{E,0}).  Gauss: div E = n mod 3.
# Question: is the grouping in triples readable from the strings (each string component holds exactly 3 charges)? And do fermion signs matter?
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, itertools, sys, time
Lx,Ly,N,q=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); hs=[float(v) for v in sys.argv[5].split(',')]; Js=[float(v) for v in sys.argv[6].split(',')]
V=Lx*Ly; s=lambda x,y:x*Ly+y; links=[(s(x,y),s(x+1,y)) for x in range(Lx-1) for y in range(Ly)]+[(s(x,y),s(x,y+1)) for x in range(Lx) for y in range(Ly-1)]
nl=len(links); par=list(range(V))
def fd(a):
    while par[a]!=a: a=par[a]
    return a
tree=[];free=[]
for i,(a,b) in enumerate(links):
    ra,rb=fd(a),fd(b)
    if ra!=rb: par[ra]=rb; tree.append(i)
    else: free.append(i)
# solve Gauss: for each site sum_out E - sum_in E = n (mod q)
D=np.zeros((V,nl),int)
for i,(a,b) in enumerate(links): D[a,i]+=1; D[b,i]-=1
A=D[:,tree]; Ai=np.rint(np.linalg.pinv(A)*V).astype(int)  # A is a tree incidence matrix; integer solution via elimination of the last site
Ar=np.rint(np.linalg.inv(A[:-1])).astype(int); F=len(free)
occs=np.array([sum(1<<i for i in c) for c in itertools.combinations(range(V),N)]); rank=np.full(1<<V,-1); rank[occs]=np.arange(len(occs))
no=len(occs); nf=q**F; dim=no*nf; t0=time.time()
nocc=((occs[:,None]>>np.arange(V))&1); fr=(np.arange(nf)[:,None]//q**np.arange(F))%q
Et=((nocc[:,:-1]@Ar.T)[:,None,:]-((fr@D[:-1][:,free].T)@Ar.T)[None])%q
E=np.zeros((dim,nl),np.int8); E[:,tree]=Et.reshape(dim,-1); E[:,free]=np.tile(fr,(no,1)); del Et
occ=np.repeat(occs,nf); code=np.tile(np.arange(nf),no); chk=(E.astype(int)@D.T-np.repeat(nocc,nf,0))%q; assert (chk[:, :-1]==0).all() and (chk[:,-1]==0).all(), 'Gauss (needs N = 0 mod q)'
def shift(code,l,d):  # change of free link l by d
    j=free.index(l); e=(code//q**j)%q; return code+(((e+d)%q)-e)*q**j
rows,cols,vF,vB=[],[],[],[]
for l,(a,b) in enumerate(links):
    m=np.nonzero(((occ>>b)&1==1)&((occ>>a)&1==0))[0]; o=occ[m]; o2=o^(1<<a)^(1<<b); lo,hi=min(a,b),max(a,b)
    mask=((1<<hi)-1)^((1<<(lo+1))-1); sg=1-2*(np.array([bin(z).count('1') for z in range(1<<V)],np.int8)[o&mask]%2)
    c2=code[m] if l in tree else shift(code[m],l,1)   # charge moves b->a: flux on (a->b) raised by one
    j=rank[o2]*nf+c2; rows+=[j,m]; cols+=[m,j]; vF+=[-sg,-sg]; vB+=[-np.ones(len(m))]*2
r=np.concatenate(rows).astype(np.int32); c=np.concatenate(cols).astype(np.int32); HF=sp.csr_matrix((np.concatenate(vF).astype(float),(r,c)),(dim,dim)); HB=sp.csr_matrix((np.concatenate(vB).astype(float),(r,c)),(dim,dim))
lk={v:i for i,v in enumerate(links)}; P=sp.csr_matrix((dim,dim)); idx=np.arange(dim); base=np.repeat(np.arange(no),nf)*nf
for x in range(Lx-1):
    for y in range(Ly-1):
        L=[(lk[(s(x,y),s(x+1,y))],1),(lk[(s(x+1,y),s(x+1,y+1))],1),(lk[(s(x,y+1),s(x+1,y+1))],-1),(lk[(s(x,y),s(x,y+1))],-1)]; cc=code
        for l,d in L:
            if l in free: cc=shift(cc,l,d)
        P=P+sp.csr_matrix((-np.ones(dim),(base+cc,idx)),(dim,dim))
P=P+P.T if q>2 else P
nz=(E!=0); diag=nz.sum(1).astype(float)
# components of the string graph and their charge counts
lab=np.tile(np.arange(V),(dim,1)).astype(np.int8)
for _ in range(V):
    old=lab.copy()
    for l,(a,b) in enumerate(links):
        mn=np.minimum(lab[:,a],lab[:,b]); lab[:,a]=np.where(nz[:,l],mn,lab[:,a]); lab[:,b]=np.where(nz[:,l],mn,lab[:,b])
    if (old==lab).all(): break
cnt=np.zeros((dim,V),np.int8); n_=np.repeat(nocc,nf,0)
for v in range(V): np.add.at(cnt,(np.arange(dim),lab[:,v]),n_[:,v].astype(np.int8))
ok=((cnt==0)|(cnt==q)).all(1)
print(f'{Lx}x{Ly} N={N} Z{q} dim {dim} build {time.time()-t0:.0f}s, fraction of basis with exact {q}-groups {ok.mean():.3f}',flush=True)
for J in Js:
    for h in hs:
        out=[]
        for H0 in (HF,HB):
            w,v=sla.eigsh(H0+J*P+sp.diags(h*diag),k=1,which='SA',tol=1e-6,v0=np.ones(dim)); out.append((w[0],(v[:,0]**2)[ok].sum(),(v[:,0]**2@diag)))
        print(f' J {J} h {h}: E_F {out[0][0]:.4f} E_B {out[1][0]:.4f} (E_F-E_B)/|E_F| {(out[0][0]-out[1][0])/abs(out[0][0]):.3f} | weight in exact groups: fermions {out[0][1]:.3f} bosons {out[1][1]:.3f} | <string length> {out[0][2]:.2f}  [{time.time()-t0:.0f}s]',flush=True)
