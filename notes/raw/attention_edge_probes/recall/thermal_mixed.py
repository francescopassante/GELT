import sys, torch, time
sys.path.insert(0,'.')
from gelt.thermal_recall import *
torch.set_num_threads(1); kind=sys.argv[1]; L,Lt,C=12,12,4; G=finite_group('2I')
for beta in map(float,sys.argv[2].split(',')):
    t0=time.time(); gen=torch.Generator().manual_seed(2); U=start(kind,C,(Lt,L,L),G,gen); out=[]
    for k in range(1,401):
        heatbath_sweep(U,G,beta,gen)
        if k in (25,50,100,200,300,400): out.append([round(v,2) for v in (plaquettes(U)<1-1e-3).float().mean((1,2,3,4)).tolist()])
    print(f'{kind:5s} b {beta:5.2f} flux density per chain after 25 50 100 200 300 400 sweeps:',*out,f'[{time.time()-t0:.0f}s]',flush=True)
