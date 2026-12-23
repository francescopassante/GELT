# train the smearing directly on the taste splitting (Hellmann-Feynman), mean plaquette held at HYP's
import sys; from stag import *
b=float(sys.argv[1]); sd=int(sys.argv[2]); modes=sys.argv[3].split(','); N=int(sys.argv[4]); t=time.time()
sig=np.stack([np.eye(2),1j*np.array([[0,1],[1,0]]),1j*np.array([[0,-1j],[1j,0]]),1j*np.diag([1.,-1])])
L=(6,)*4; Nn=6**4; idx=np.arange(Nn).reshape(L); x=np.indices(L); even=(x.sum(0)%2==0).ravel(); ev=np.repeat(even,2)
ETA=[(-1.)**(x[:m].sum(0) if m else np.zeros(L))*(np.where(x[0]==5,-1.,1.) if m==0 else 1.) for m in range(4)]; NB=[np.roll(idx,-1,axis=m).ravel() for m in range(4)]
def dop(V):
    D=0
    for m in range(4):
        T=sp.bsr_matrix((q2m(V[m]).reshape(Nn,2,2)*ETA[m].reshape(Nn,1,1),NB[m],np.arange(Nn+1)),shape=(2*Nn,2*Nn)).tocsr(); D=D+.5*(T-T.conj().T)
    return D.tocsr()[ev][:,~ev]
def low(V,nd=9,vec=False):
    B=dop(V); Bh=B.conj().T.tocsr(); n=B.shape[0]
    w,u=eigsh(LinearOperator((n,n),matvec=lambda v:B@(Bh@v),dtype=complex),k=2*nd+4,which='SA',ncv=70,tol=1e-4); o=np.argsort(w); w=np.sqrt(np.abs(w[o])); u=u[:,o]; keep=[0]
    for i in range(1,len(w)):
        if w[i]-w[keep[-1]]>1e-4*max(w[i],.02): keep.append(i)
    keep=keep[:nd]; w=w[keep]
    if not vec: return w
    u=u[:,keep]; v=(Bh@u)/w; full=np.zeros((2*Nn,len(w)),complex); full[ev]=u; ful2=np.zeros_like(full); ful2[~ev]=v; return w,full,ful2
def grad(V,co,uf,vf):       # d(sum co_i lam_i)/dV
    G=[]; uf=uf.reshape(Nn,2,-1); vf=vf.reshape(Nn,2,-1)
    for m in range(4):
        e=ETA[m].reshape(Nn,1); a=np.einsum('xai,qab,xbi,i->xq',uf.conj(),sig,vf[NB[m]],co)           # x even: +eta/2 M
        c=np.einsum('xai,qba,xbi,i->xq',uf[NB[m]].conj(),sig.conj(),vf,co)                               # x odd : -eta/2 M^dag
        G.append(torch.tensor((.5*e*(a-c).real).reshape(L+(4,)),dtype=torch.float32))
    return G
def nu_of(w):
    f=lambda nu:np.mean(w[nu:nu+6][1::2]-w[nu:nu+6][::2])/np.mean(np.diff((w[nu:nu+6][1::2]+w[nu:nu+6][::2])/2)); return int(np.argmin([f(n) for n in range(3)]))
def coef(nu):
    s=np.zeros(9); g=np.zeros(9); s[nu+1:nu+6:2]=1/3; s[nu:nu+6:2]=-1/3; g[nu+4:nu+6]=.25; g[nu:nu+2]=-.25; return s,g
U=torch.load(f'U_tr_{b}.pt'); h=Smear('static').eval(); h2=load(b,'hyp2')
with torch.no_grad(): tgt=(1-plaq(h(U))).mean().item(); V2=h2(U); nu=[nu_of(low([v[c] for v in V2])) for c in range(16)]
# finite-difference check of the gradient
with torch.no_grad(): V=[v[0].double() for v in h(U)]
w,uf,vf=low(V,vec=True); co=np.zeros(9); co[2]=1; G=grad(V,co,uf,vf); r=torch.randn(6,6,6,6,4).double(); Vp=[v.clone() for v in V]; Vp[1]=V[1]+1e-4*r; Vm=[v.clone() for v in V]; Vm[1]=V[1]-1e-4*r
print('FD',(low(Vp)[2]-low(Vm)[2])/2e-4,'HF',(G[1].double()*r).sum().item(),f'{time.time()-t:.0f}s',flush=True)
Ms={}
for mode in modes:
    torch.manual_seed(sd); rg=np.random.default_rng(sd); m=Smear(mode); op=torch.optim.Adam(m.parameters(),lr=.08); sc=torch.optim.lr_scheduler.CosineAnnealingLR(op,N); S,Gp=.028,.079
    for i in range(N):
        c=[int(z) for z in rg.choice(16,2,replace=False)]; V=m([u[c] for u in U]); l=30*torch.log((1-plaq(V)).mean()/tgt)**2
        for q,cc in enumerate(c):
            vv=[v[q].detach() for v in V]; w,uf,vf=low(vv,vec=True); a,g=coef(nu[cc]); S=.9*S+.1*(a@w); Gp=.9*Gp+.1*(g@w)
            GG=grad(vv,(a-S/Gp*g)/Gp/2,uf,vf); l=l+sum((v[q]*k).sum() for v,k in zip(V,GG))*4
        op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); op.step(); sc.step()
    Ms[mode]=m.eval(); torch.save(m.state_dict(),f'mt_{b}_{mode}_{sd}.pt'); print(mode,'trained',[round(z,2) for z in torch.sigmoid(m.a).tolist()],round(m.k.item(),2) if hasattr(m,'k') else '',f'{time.time()-t:.0f}s',flush=True)
if not os.path.exists('U_ts.pt'): torch.save(ens(b,L=L,B=32,n=50,seed=77),'U_ts.pt')
T=torch.load('U_ts.pt'); Z={}
with torch.no_grad():
    V2=h2(T); nus=[nu_of(low([v[c] for v in V2])) for c in range(32)]
    for k,f in dict(hyp=h,**Ms).items():
        V=f(T); mp=(1-plaq(V)).mean().item(); Z[k]=(mp,np.array([[z@low([v[c] for v in V]) for z in coef(n)] for c,n in enumerate(nus)]))
rng=np.random.default_rng(0); I=rng.integers(0,32,(500,32)); rat=lambda s:s[:,0].mean()/s[:,1].mean()
for k,(mp,s) in Z.items():
    o=[]
    for ref in ('hyp',modes[0]):
        d=np.array([rat(s[i])/rat(Z[ref][1][i])-1 for i in I]); o.append(f'vs {ref} {100*(rat(s)/rat(Z[ref][1])-1):+.1f}+-{100*d.std():.1f}%')
    print(b,sd,f'{k:7s} 1-P {mp:.4f} ratio {rat(s):.3f}',*o,f'{time.time()-t:.0f}s',flush=True)
