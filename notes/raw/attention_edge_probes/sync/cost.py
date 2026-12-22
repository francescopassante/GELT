# accuracy against single-thread time per graph: classical, Monte Carlo at several lengths, one attention pass, attention as a start for Monte Carlo
import sys,time
from classical import *
import mc2,hard
from tri import tri_solver
torch.set_num_threads(1); ck,p,n,B=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); mc2.n=n; net=hard.Net('attn'); net.load_state_dict(torch.load(ck))
U,A,Om,o=graphs(B,n,torch.Generator().manual_seed(4321),'uniform',16,p,.1); f=lambda e:'%.1f/%.1f'%tuple(x.mean().item() for x in e); R=[]
def T(fn): t=time.time(); x=fn(); return x,(time.time()-t)/B*1000
c,tc=T(lambda:mc2.start(U,A)); R.append(f'IRLS {f(err(c,Om))} {tc:.0f}ms')
with torch.no_grad():
    (ph,K),t1=T(lambda:prep_(U,A) if False else hard.prep(U,A)); a,t2=T(lambda:torch.cat([net(U[i:i+16],A[i:i+16],ph[i:i+16],K[i:i+16])[-1][:,:,0] for i in range(0,B,16)])); R.append(f'ATTENTION {f(err(a,Om))} {t1+t2:.0f}ms (starts {t1:.0f} net {t2:.0f})')
for sw in (50,100,200): m,t=T(lambda:mc2.chain(U,A,Om,c,p,.1,sw)); R.append(f'IRLS+MCMC{sw} {f(err(m,Om))} {t+tc:.0f}ms')
for sw in (25,50): m,t=T(lambda:mc2.chain(U,A,Om,a,p,.1,sw,anneal=False)); R.append(f'ATTENTION+MCMC{sw} {f(err(m,Om))} {t+t1+t2:.0f}ms')
for sw in (25,50): m,t=T(lambda:mc2.chain(U,A,Om,c,p,.1,sw,anneal=False)); R.append(f'IRLS+cold MCMC{sw} {f(err(m,Om))} {t+tc:.0f}ms')
print(f'n {n} p {p}:',' | '.join(R),flush=True)
