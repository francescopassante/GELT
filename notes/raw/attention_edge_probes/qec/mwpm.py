import sys,time,networkx as nx
from tc import *
L,p,N=int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]); s,l=sample(N,L,p,torch.Generator().manual_seed(9)); t=time.time(); bad=0
def dist(a,b): return sum(min((x-y)%L,(y-x)%L) for x,y in zip(a,b))
def cross(a,b,m): d=(b[m]-a[m])%L; return a[m],d if d<=L/2 else d-L          # signed displacement along m
for n in range(N):
    ok=True
    for sec in (0,1):
        D=[tuple(q) for q in s[n,sec].nonzero().tolist()]; G=nx.Graph(); G.add_nodes_from(range(len(D))); G.add_weighted_edges_from((i,j,-dist(D[i],D[j])) for i in range(len(D)) for j in range(i)); par=[0,0]
        for i,j in nx.max_weight_matching(G,maxcardinality=True):
            a,b=D[i],D[j]
            for m in (0,1):                                    # does the shortest path cross reference line 0 of direction m?
                x0,d=cross(a,b,m); x1=x0+d
                if sec==0: c=(1 if x0==0 or False else 0) if False else ((min(x0,x1)<0<=max(x0,x1)) or (min(x0,x1)<L<=max(x0,x1)))
                else: c=((min(x0,x1)<=0<max(x0,x1)) or (min(x0,x1)<=L<max(x0,x1)))
                par[m]^=int(c)
        # sector 0 (plaquettes, X errors): moving along axis 0 crosses mu=1 links ... labels are (ex0 along 0 at column j=axis1), (ex1 along 1 at row j=axis0)
        want=(l[n,1,0].item(),l[n,0,0].item()) if sec==0 else (l[n,2,0].item(),l[n,3,0].item())
        ok&=(par[0]==want[0] and par[1]==want[1])
    bad+=not ok
print(f'L{L} p{p} MWPM logical error {bad/N:.4f} +- {(bad/N*(1-bad/N)/N)**.5:.4f} [{time.time()-t:.0f}s]')
