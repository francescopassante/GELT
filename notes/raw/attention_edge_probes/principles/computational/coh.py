# colour coherence of the lowest mode's quaternionic projector Psi(x)Psi(y)^dag with straight spatial transport; rigid shift with the config
import numpy as np
z=np.load('modes_L24_b12.0.npz');U=z['U'];psi=z['psi'];n=len(U);Nt,L=4,24;ps=psi.reshape(n,Nt,L,L,2,2)
W=ps;T=np.broadcast_to(np.eye(2),(n,Nt,L,L,2,2));dg=lambda a:np.swapaxes(a.conj(),-1,-2)
co=np.indices((Nt,L,L))
for r in range(1,9):
    T=T@np.roll(U[:,1],-(r-1),2);  # x -> x+r in direction 1
    G=ps@dg(np.roll(ps,-r,2));a=np.trace(G@dg(T),axis1=-2,axis2=-1).real/2;no=np.sqrt((abs(G)**2).sum((-2,-1))/2)
    s=(-1.)**(co[0]*r) # staggered phase eta_1^r
    print(r,"signed coherence (amplitude weighted) %.3f  |.| %.3f  random %.3f ; T alone <Tr> n/a"%((abs((a*s).sum((1,2,3)))/no.sum((1,2,3))).mean(),(abs(a).sum((1,2,3))/no.sum((1,2,3))).mean(),4/(3*np.pi)))
