# Samples to threshold: attention (one shared score) vs an offset-resolved static bank (K=V vector channels, contains the rule exactly) vs K<V.
import torch,time,math
torch.set_num_threads(2); torch.manual_seed(0)
def batch(B,V,Nc):
    occ=torch.rand(B,V).argsort(1)[:,:Nc]; q=torch.nn.functional.normalize(torch.randn(B,3),dim=-1)
    X=torch.nn.functional.normalize(torch.randn(B,Nc,3),dim=-1); X[:,0]=-q
    F=torch.zeros(B,V,3); F[torch.arange(B)[:,None],occ]=X; m=torch.zeros(B,V); m[torch.arange(B)[:,None],occ]=1
    return q,F,m,occ[:,0]
class S(torch.nn.Module):
    def __init__(s,V,K,h=256,eye=False):
        super().__init__(); s.w=torch.nn.Parameter(torch.eye(V)[:, :K]*1. if eye else torch.randn(V,K)/math.sqrt(8))
        s.u=torch.nn.Parameter(torch.randn(V,K)/math.sqrt(8))
        s.f=torch.nn.Sequential(torch.nn.Linear(2*K,h),torch.nn.SiLU(),torch.nn.Linear(h,h),torch.nn.SiLU(),torch.nn.Linear(h,V))
    def forward(s,q,F,m): return s.f(torch.cat([torch.einsum('bvi,vk,bi->bk',F,s.w,q),m@s.u],1))
class A(torch.nn.Module):
    def __init__(s): super().__init__(); s.f=torch.nn.Sequential(torch.nn.Linear(1,16),torch.nn.SiLU(),torch.nn.Linear(16,1))
    def forward(s,q,F,m): return s.f(4*torch.einsum('bvi,bi->bv',F,q)[...,None])[...,0]
def run(name,net,V,Nc,lr,T,B=512):
    opt=torch.optim.Adam(net.parameters(),lr=lr); t0=time.time(); n=0; hit={}; tr=[]
    while time.time()-t0<T:
        q,F,m,y=batch(B,V,Nc); z=net(q,F,m).masked_fill(m==0,-1e9); L=torch.nn.functional.cross_entropy(z,y); opt.zero_grad(); L.backward(); opt.step(); n+=1
        if n%25==0:
            with torch.no_grad():
                q,F,m,y=batch(2000,V,Nc); a=(net(q,F,m).masked_fill(m==0,-1e9).argmax(1)==y).float().mean().item()
            for th in (.5,.7,.8):
                if a>=th and th not in hit: hit[th]=n*B
            last=a
    print(f'V {V} Nc {Nc} {name:22s} final {last:.3f} after {n*B/1e3:.0f}k samples; samples to .5/.7/.8:',{k:f'{v/1e3:.0f}k' for k,v in hit.items()},flush=True)
for V in (12,24,48):
    run('attention',A(),V,6,1e-2,3); run('static K=V',S(V,V),V,6,2e-3,7); run('static K=V one-hot',S(V,V,eye=True),V,6,2e-3,7)
