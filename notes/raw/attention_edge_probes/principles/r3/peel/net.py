import torch, torch.nn as nn, torch.nn.functional as Fn, numpy as np, time, pickle, sys
from lib import *
from gen import feats, tokens, cooled
torch.set_num_threads(2)
K=16
def sparse(x,Sy):
    n=len(Sy); s=Sy.copy(); s[np.arange(n),np.arange(n)]=-99; k=min(K,n-1); J=np.argsort(-s,1)[:,:k]; r=np.arange(n)[:,None]
    pos=np.full((n,n),-1); pos[r,J]=np.arange(k)[None]; rev=pos[J,r]; ok=s[r,J]>-24
    pad=lambda a,v:np.concatenate([a,np.full((n,K-k)+a.shape[2:],v,a.dtype)],1) if k<K else a
    return pad(x[r,J].astype(np.float32),0),pad(J,0),pad(rev,-1),pad(ok,False),pad(s[r,J].astype(np.float32),-99)
class Net(nn.Module):
    def __init__(s,arm,F=28,C=32,L=3,H=4):
        super().__init__(); s.arm=arm; s.H=H; s.e=nn.Linear(F,C); s.L=L
        s.n1=nn.ModuleList(nn.LayerNorm(C) for _ in range(L)); s.n2=nn.ModuleList(nn.LayerNorm(C) for _ in range(L))
        s.q=nn.ModuleList(nn.Linear(C,2*C) for _ in range(L)); s.v=nn.ModuleList(nn.Linear(C,C) for _ in range(L)); s.o=nn.ModuleList(nn.Linear(C,C) for _ in range(L)); s.r=nn.ModuleList(nn.Linear(C,C) for _ in range(L))
        s.m=nn.ModuleList(nn.Sequential(nn.Linear(2*C,2*C),nn.GELU(),nn.Linear(2*C,C)) for _ in range(L)); s.out=nn.Linear(C,1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias); s.t=nn.Parameter(torch.ones(1))
    def forward(s,x,J,rev,ok,S):
        B,n,k,_=x.shape; h=s.e(x)*ok[...,None]; bi=torch.arange(B)[:,None,None]
        def tr(h): return h[bi,J,rev.clamp_min(0)]*((rev>=0)&ok)[...,None]
        for l in range(s.L):
            z=s.n1[l](h); v=s.v[l](z).view(B,n,k,s.H,-1); q,ke=s.q[l](z).view(B,n,k,s.H,-1).chunk(2,-1)
            if s.arm=='attn':
                a=torch.einsum('bnihc,bnjhc->bnhij',q,ke)/q.shape[-1]**.5; a=a.masked_fill(~ok[:,:,None,None],-1e9).softmax(-1); u=torch.einsum('bnhij,bnjhc->bnihc',a,v)
            else: # static: key-only gate times value, uniform sum over the same tokens; own query gate kept local (same parameters)
                w=ok[...,None,None]/8.; u=(torch.sigmoid(ke)*v*w).sum(2,keepdim=True)*torch.sigmoid(q)
            h=h+s.o[l](u.reshape(B,n,k,-1)); h=h+s.r[l](tr(h)); h=h+s.m[l](torch.cat([s.n2[l](h),z],-1))
        o=s.out(h)[...,0]; o=o+torch.where((rev>=0)&ok,o[bi,J,rev.clamp_min(0)],torch.zeros(()))
        return (s.t*S+o).masked_fill(~ok,-1e9)
def batch(items):
    n=max(len(a[0]) for a in items); f=lambda q,v:torch.from_numpy(np.stack([np.concatenate([a[q],np.full((n-len(a[q]),)+a[q].shape[1:],v,a[q].dtype)]) for a in items]))
    return f(0,0),f(1,0),f(2,-1),f(3,False),f(4,-99),f(5,-1)
if __name__=='__main__':
    arm,tr,sec,seed,out=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
    import os
    c=tr+'.sp'
    if not os.path.exists(c):
        X,Y=pickle.load(open(tr,'rb')); D=[]
        for x,y in zip(X,Y):
            Sy=x[...,24].astype(np.float32)*5; a=sparse(x,Sy); h=(a[1]==y[:,None])&a[3]; D.append(a+(np.where(h.any(1),h.argmax(1),-1),))
        pickle.dump(D,open(c,'wb')); 
    D=pickle.load(open(c,'rb')); torch.manual_seed(seed); rng=np.random.default_rng(seed); net=Net(arm); va=D[-300:]; D=D[:-300]
    opt=torch.optim.AdamW(net.parameters(),lr=3e-3,weight_decay=1e-3); t0=time.time(); st=0; D.sort(key=lambda a:len(a[0])); 
    def ce(net,b): o=net(*b[:5]); y=b[5]; return Fn.cross_entropy(o[y>=0],y[y>=0])
    vb=[batch(va[k:k+50]) for k in range(0,300,50)]
    ev=lambda:np.mean([ce(net,b).item() for b in vb])
    with torch.no_grad(): v0=ev()
    while (u:=(time.time()-t0)/sec)<1:
        k=int(rng.integers(0,len(D)-24)); b=batch(D[k:k+24]); 
        for g in opt.param_groups: g['lr']=3e-3*min(1,st/50)*(0.5+0.5*np.cos(np.pi*u))+1e-6
        L=ce(net,b); opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); st+=1
    with torch.no_grad(): print(arm,seed,'par',sum(p.numel() for p in net.parameters()),'steps',st,'val CE hand %.4f -> %.4f'%(v0,ev()),'missing',np.mean(np.concatenate([a[5] for a in va])<0),flush=True)
    torch.save((arm,net.state_dict()),out)
