import torch,math,sys,time
from core import mul,dag
def group(name):
    if name=='Z2': return torch.tensor([[1.,0,0,0],[-1,0,0,0]])
    I=torch.eye(4); q8=torch.cat([I,-I])
    if name=='Q8': return q8
    h=torch.tensor([[a,b,c,d] for a in(.5,-.5) for b in(.5,-.5) for c in(.5,-.5) for d in(.5,-.5)]); T=torch.cat([q8,h])
    if name=='2T': return T
    if name=='2I':
        import itertools; phi=(1+5**.5)/2; base=[phi/2,.5,1/(2*phi),0.]; out=[T]
        for p in itertools.permutations(range(4)):
            inv=sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))
            if inv%2==0:
                for s in itertools.product((1,-1),repeat=3):
                    v=[base[0]*s[0],base[1]*s[1],base[2]*s[2],0.]; out.append(torch.tensor([[v[p[i]] for i in range(4)]]))
        return torch.cat(out)
D3=3
def shift(a,m,s=1): return torch.roll(a,-s,dims=1+m)
def staple_sum(U,m):
    A=0
    for n in range(3):
        if n!=m:
            A=A+mul(mul(U[n],shift(U[m],n)),dag(shift(U[n],m)))
            d=shift(U[n],n,-1); A=A+mul(mul(dag(d),shift(U[m],n,-1)),shift(d,m))
    return A
def sweep(U,G,beta,gen,par):
    for m in range(3):
        for p in (0,1):
            A=staple_sum(U,m); lw=beta*(A@G.T)                      # Re Tr(g A^dag)/2 = g.A
            gum=-torch.log(-torch.log(torch.rand(lw.shape,generator=gen).clamp(1e-12,1-1e-7)))
            new=G[(lw+gum).argmax(-1)]; U[m]=torch.where((par==p)[None,...,None],new,U[m])
    return U
def run(name,beta,L=16,B=2,n=150,start='cold',seed=0):
    G=group(name); gen=torch.Generator().manual_seed(seed); sh=(B,L,L,L)
    U=[(G[0].expand(sh+(4,)).clone() if start=='cold' else G[torch.randint(len(G),sh,generator=gen)]) for _ in range(3)]
    g=torch.meshgrid(*[torch.arange(L)]*3,indexing='ij'); par=sum(g)%2
    for i in range(n): U=sweep(U,G,beta,gen,par)
    return U
def P(U,m,n): return mul(mul(U[m],shift(U[n],m)),dag(mul(U[n],shift(U[m],n))))
if __name__=='__main__':
    name=sys.argv[1]
    for b in [float(x) for x in sys.argv[2].split(',')]:
        r=[]
        for st in ('cold','hot'):
            U=run(name,b,L=12,B=2,n=100,start=st); p=torch.stack([P(U,0,1),P(U,0,2),P(U,1,2)])[...,0]
            r+= [p.mean().item(),(p<1-1e-3).float().mean().item()]
        print(name,b,'plaq cold %.3f hot %.3f'%(r[0],r[2]),'flux density cold %.3f hot %.3f'%(r[1],r[3]),flush=True)
