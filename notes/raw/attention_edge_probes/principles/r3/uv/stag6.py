# small box = wide spacing, so quartets are visible. nu fixed per cfg by hyp2 (more smoothing), same for every arm; paired
import sys; from stag import *
b=float(sys.argv[1]); B=int(sys.argv[2]); names=sys.argv[3].split(','); t=time.time()
U=ens(b,L=(6,)*4,B=B,n=50,seed=77); R={}
print('gen',f'{time.time()-t:.0f}s',flush=True)
for nm in ['hyp2']+names:
    f=load(b,nm)
    with torch.no_grad(): V=f(U); mp=(1-plaq(V)).mean().item()
    r=[spec([v[c] for v in V],k=22) for c in range(B)]; R[nm]=np.array([x[:9] for x in r])
    print(nm,round(mp,4),f'{time.time()-t:.0f}s',flush=True)
np.savez(f'stag6_{b}.npz',**R)
def parts(x,nu): y=x[nu:nu+6]; return np.mean(y[1::2]-y[::2]),np.mean(np.diff((y[1::2]+y[::2])/2))
nus=[int(np.argmin([parts(x,nu)[0]/parts(x,nu)[1] for nu in range(3)])) for x in R['hyp2']]; print('nu counts',np.bincount(nus))
S={k:np.array([parts(x,nu) for x,nu in zip(v,nus)]) for k,v in R.items()}
rat=lambda s:s[:,0].mean()/s[:,1].mean()
rng=np.random.default_rng(0); I=rng.integers(0,B,(500,B)); h=S['hyp_0']
z=np.array(nus)>0
for k,s in S.items():
    d=np.array([rat(s[i])/rat(h[i])-1 for i in I]); l=np.log(R[k][z,0]/R[k][z].mean(1))-np.log(R['hyp_0'][z,0]/R['hyp_0'][z].mean(1))
    print(b,f'{k:8s} splitting {s[:,0].mean():.4f} spacing {s[:,1].mean():.4f} ratio {rat(s):.3f} vs HYP {100*(rat(s)/rat(h)-1):+.1f}% +- {100*d.std():.1f}% | would-be zero modes ({z.sum()} cfg) dlog {l.mean():+.3f} +- {l.std()/max(z.sum(),1)**.5:.3f}')
