# 2D SU(2)+Wilson fermions: second derivative of log det w.r.t. temporal links at x and y, H_ab (3x3 colour matrix).
# total size |H|^2 (pion-like, no area law) vs part aligned with the path-averaged adjoint transport (area law).
import sys,torch,numpy as np,time
sys.path.insert(0,'/Users/francescopassante/Desktop/Tesi/GELT')
from gelt.lattice import SU,random_links
from gelt.sampler import heatbath_overrelaxation_sweep
torch.manual_seed(0); t0=time.time(); G=SU(2); L=16; beta=float(sys.argv[1]); m0=float(sys.argv[2]); ncfg=int(sys.argv[3])
sig=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)/2
g2=[np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]])]; one=np.eye(2); V=L*L; I=np.arange(V).reshape(L,L)
U=random_links(L,2,G,torch.complex128)
def sweep(U): return heatbath_overrelaxation_sweep(U,G,beta)
r0=sweep(U); tup=isinstance(r0,tuple); nxt=lambda U:(sweep(U)[0] if tup else sweep(U))
for _ in range(60): U=nxt(U)
acc={}
for c in range(ncfg):
    for _ in range(12): U=nxt(U)
    u=U.numpy(); N=4*V; M=np.zeros((V,4,V,4),complex); x=I.ravel(); M[x,:,x,:]+=(m0+2)*np.eye(4)
    hop=[]
    for a in range(2):
        y=np.roll(I,-1,a).ravel(); uu=u[a].reshape(V,2,2); s=np.where((np.indices((L,L))[0].ravel()==L-1)&(a==0),-1,1)
        f=-.5*np.einsum('ij,xab->xiajb',one-g2[a],uu*s[:,None,None]).reshape(V,4,4); b=-.5*np.einsum('ij,xab->xiajb',one+g2[a],uu.conj().transpose(0,2,1)*s[:,None,None]).reshape(V,4,4)
        M[x,:,y,:]+=f; M[y,:,x,:]+=b
        if a==0: F,B,Y=f,b,y
    S=np.linalg.inv(M.reshape(N,N)).reshape(V,4,V,4).transpose(0,2,1,3)  # S[x,y] 4x4
    T=np.stack([np.kron(one,t) for t in sig])
    # dD_a(x): row x col y: i T F ; row y col x: -i B T
    for x0 in range(0,V,37):
        for r in range(1,L//2+1):  # y displaced along the spatial axis, straight path
            x1=np.roll(I,-r,1).ravel()[x0]; H=np.zeros((3,3))
            y0,y1=Y[x0],Y[x1]
            P0=[(x0,y0,[1j*t@F[x0] for t in T]),(y0,x0,[-1j*B[x0]@t for t in T])]
            P1=[(x1,y1,[1j*t@F[x1] for t in T]),(y1,x1,[-1j*B[x1]@t for t in T])]
            for (p,q,va) in P0:
                for (k,l,vb) in P1:
                    for a in range(3):
                        z=S[l,p]@va[a]@S[q,k]
                        for b in range(3): H[a,b]-=np.trace(z@vb[b]).real
            W=np.eye(2); i,j=divmod(x0,L)
            for s_ in range(r): W=W@u[1][i,(j+s_)%L]
            Ad=np.array([[2*np.trace(sig[a]@W@sig[b]@W.conj().T).real for b in range(3)] for a in range(3)])
            acc.setdefault(r,[]).append(((H**2).sum(),(H*Ad).sum()/np.sqrt(3)))
print(f"beta={beta} m0={m0} plaq={(np.einsum('...ii',(u[0]@np.roll(u[1],-1,0)@np.roll(u[0],-1,1).conj().swapaxes(-1,-2)@u[1].conj().swapaxes(-1,-2))).real/2).mean():.3f} t={time.time()-t0:.0f}s")
print(" r  rms|H|   coherent mean/rms   aligned fraction of |H|^2 (random 0.111)   cv of |H|")
for r,v in acc.items():
    v=np.array(v); print(" %d  %.2e  %+.3f  %.3f  %.2f"%(r,np.sqrt(v[:,0].mean()),v[:,1].mean()/np.sqrt(v[:,0].mean()),(v[:,1]**2).sum()/v[:,0].sum(),np.sqrt(v[:,0]).std()/np.sqrt(v[:,0]).mean()))
