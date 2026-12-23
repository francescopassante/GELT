# 2D U(1) Wilson fermions on an L x L torus, exact quenched sampling (plaquettes von Mises with the global constraint, uniform holonomies),
# exact log|det D|. Stores plaquette angles, all Polyakov loops (both directions, every line), Q, log|det|.
import numpy as np, time, sys
L=int(sys.argv[1]); beta=float(sys.argv[2]); m0=float(sys.argv[3]); N=int(sys.argv[4]); seed=int(sys.argv[5]); out=sys.argv[6]
src=open('/Users/francescopassante/Desktop/Tesi/GELT/notes/raw/attention_edge_probes/principles/sampling/schwinger.py').read().split("base=np.zeros")[0]
src="\n".join(l for l in src.split("\n") if not l.startswith("L=") and not l.startswith("rng="))
V=L*L; rng=np.random.default_rng(seed); t0=time.time(); exec(src)
F=np.zeros((N,L,L),np.float32); P=np.zeros((N,2,L),np.float32); Q=np.zeros(N,np.int8); Y=np.zeros(N)
for n in range(N):
    A=sample(); F[n]=plaq(A); Q[n]=round(F[n].sum()/2/np.pi); Y[n]=np.linalg.slogdet(D(A))[1]
    P[n,0]=A[0].sum(0); P[n,1]=A[1].sum(1)   # Polyakov loops: direction-0 links summed along axis 0, one per line x1; and direction 1
print(f'L {L} beta {beta} m0 {m0} N {N} {time.time()-t0:.0f}s  sd logdet {Y.std():.3f}  <Q^2> {np.mean(Q.astype(float)**2):.2f}')
np.savez_compressed(out,F=F,P=P,Q=Q,Y=Y,L=L,beta=beta,m0=m0)
