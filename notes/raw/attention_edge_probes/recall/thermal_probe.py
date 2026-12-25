import sys, torch, time
sys.path.insert(0,'.')
from gelt.thermal_recall import *
torch.set_num_threads(1); name,kind=sys.argv[1:3]; L,Lt,C=16,12,4
G,orb=finite_group(name),colour_orbit(name)
def r2(p,y): return 1-((p-y)**2).mean().item()
for beta in map(float,sys.argv[3].split(',')):
    t0=time.time(); gen=torch.Generator().manual_seed(1); U=start(kind,C,(Lt,L,L),G,gen)
    for _ in range(int(sys.argv[4])): heatbath_sweep(U,G,beta,gen)
    P=plaquettes(U); s=f'{name} {kind:5s} b {beta:5.2f} plaq {P.mean():.3f} flux {(P<1-1e-3).float().mean():.3f} |'
    for tau in (0,1,2,4):
        near,far=([candidates(thermal_pairs(U,t,tau,18,lo,hi,orb,gen),6) for t in range(0,Lt,3)] for lo,hi in ((1,3),(4,6)))
        near,far=({k:torch.cat([q[k] for q in qs]) for k in qs[0]} for qs in (near,far))
        best=(-9,)
        for k in (0,1,2,4,8,16,32):
            p=read_softmax(near,k); g=(p@near['y']/(p@p)).item(); best=max(best,(r2(g*p,near['y']),k,g))
        z=read_linear(near); a=(z@near['y']/(z@z)).item()
        A,B=r2(best[2]*read_softmax(far,best[1]),far['y']),r2(a*read_linear(far),far['y'])
        s+=f" t{tau}: c {near['c0'].mean():.2f}/{far['c0'].mean():.2f} att {A:+.2f} lin {B:+.2f} |"
    print(s,f'[{time.time()-t0:.0f}s]',flush=True)
