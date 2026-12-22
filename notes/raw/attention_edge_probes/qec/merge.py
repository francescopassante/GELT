# Hand-written cluster merging by consensus: join the two clusters whose boundary links agree most on one relative frame; the winding holonomies are read by vote.
import sys,time,random
from collections import Counter,defaultdict
from zd import *
def solve(U,L,d,rng):
    cl={(i,j):(i,j) for i in range(L) for j in range(L)}; mem={c:[c] for c in cl}; fr={c:0 for c in cl}; pos={c:c for c in cl}      # frame value and lifted position
    links=[((i,j),((i+1)%L,j) if m==0 else (i,(j+1)%L),(1,0) if m==0 else (0,1),int(U[m,i,j])) for m in (0,1) for i in range(L) for j in range(L)]
    votes=defaultdict(Counter)
    def key(x,y,s,u):                                                  # y joined to x's cluster: frame of y should be fr[x]-u, position pos[x]+s
        A,B=cl[x],cl[y]; g=(fr[x]-u-fr[y])%d; t=(pos[x][0]+s[0]-pos[y][0],pos[x][1]+s[1]-pos[y][1]); return (A,B,g,t) if A<B else (B,A,(-g)%d,(-t[0],-t[1]))
    adj=defaultdict(list)
    for l in links: adj[l[0]].append(l); adj[l[1]].append(l); 
    for x,y,s,u in links: k=key(x,y,s,u); votes[k[:2]][k[2:]]+=1
    while len(mem)>1:
        best=None
        for ab,c in votes.items():
            (gt,n),=c.most_common(1); tot=sum(c.values()); sc=(n,n/tot,rng.random())
            if best is None or sc>best[0]: best=(sc,ab,gt)
        _,(A,B),(g,t)=best
        if len(mem[A])<len(mem[B]): A,B,g,t=B,A,(-g)%d,(-t[0],-t[1])
        for y in mem[B]: fr[y]=(fr[y]+g)%d; pos[y]=(pos[y][0]+t[0],pos[y][1]+t[1])
        touched=mem[B]; mem[A]+=mem.pop(B)
        for y in touched: cl[y]=A
        for ab in [k for k in votes if A in k or B in k]: del votes[ab]
        seen=set()
        for x in mem[A]:
            for l in adj[x]:
                if id(l) in seen: continue
                seen.add(id(l)); a,b,s,u=l
                if cl[a]!=cl[b]: k=key(a,b,s,u); votes[k[:2]][k[2:]]+=1
    W=defaultdict(Counter)
    for x,y,s,u in links:
        w=((pos[x][0]+s[0]-pos[y][0])//L,(pos[x][1]+s[1]-pos[y][1])//L); h=(fr[x]-u-fr[y])%d
        if w==(0,0): continue
        if w<(0,0): w=(-w[0],-w[1]); h=(-h)%d
        W[w][h]+=1
    return W
if __name__=='__main__':
    L,d,p,N=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); rng=random.Random(0); g=torch.Generator().manual_seed(3); e,f=zsample(N,L,d,p,torch.Generator().manual_seed(9)); a,b=torch.randint(d,(N,),generator=g),torch.randint(d,(N,),generator=g); U=e.clone(); U[:,0,0,:]+=a[:,None]; U[:,1,:,0]+=b[:,None]; h=torch.randint(d,(N,L,L),generator=g); U=torch.stack((U[:,0]+h-torch.roll(h,-1,1),U[:,1]+h-torch.roll(h,-1,2)),1)%d; t=time.time(); ok=0
    for n in range(N):
        W=solve(U[n].numpy(),L,d,rng); best=None
        for x in range(d):                                              # joint vote over all windings: h(w) = -(w0 a + w1 b)
            for y in range(d):
                s=sum(c[(-(w[0]*x+w[1]*y))%d] for w,c in W.items()); best=max(best,(s,x,y)) if best else (s,x,y)
        ok+=(best[1]==a[n].item() and best[2]==b[n].item())
    q=ok/N; print(f'Z{d} L{L} p{p} CLUSTER MERGING by consensus: DECODED {q:.3f} +- {(q*(1-q)/N)**.5:.3f} ({(time.time()-t)/N*1000:.0f} ms/conf)',flush=True)
