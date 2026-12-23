# Exact check of the partner-information bound I <= (K-1) exp(-2 M r).
# (2+1)D-like toy: spatial graph = theta graph (2 vertices x,z; 3 links), group Q8 or S3, temporal gauge (straight adjoint line at x = 1),
# Gauss projection at z only (source of any irrep allowed at x). Label = holonomy U1 U2^-1 at x.
import numpy as np, itertools
def q8():
    q={'1':np.eye(2,dtype=complex),'i':np.array([[1j,0],[0,-1j]]),'j':np.array([[0,1],[-1,0]],dtype=complex)}
    q['k']=q['i']@q['j']; E=[s*q[a] for a in '1ijk' for s in (1,-1)]; return E,2
def s3():
    c,s=np.cos(2*np.pi/3),np.sin(2*np.pi/3);R=np.array([[c,-s],[s,c]]);F=np.diag([1.,-1.])
    return [np.linalg.matrix_power(R,k)@f for k in range(3) for f in(np.eye(2),F)],2
def run(name,bt,bs):
    E,d={'q8':q8,'s3':s3}[name](); n=len(E); A=np.array([e.reshape(-1) for e in E])
    idx=lambda m:int(np.argmin(np.abs(A-m.reshape(-1)).sum(1)))
    mul=np.array([[idx(a@b) for b in E] for a in E]); inv=np.array([idx(a.conj().T) for a in E])
    chi=np.array([np.trace(e).real/d for e in E])
    k1=np.exp(bt*(chi[mul[:,inv]]-1))               # one-link kernel
    kin=np.kron(np.kron(k1,k1),k1)
    L=np.array(list(itertools.product(range(n),repeat=3)))
    P=lambda a,b:mul[L[:,a],inv[L[:,b]]]
    V=bs*(chi[P(0,1)]+chi[P(1,2)]+chi[P(0,2)]); h=np.exp(V/2)
    T=h[:,None]*kin*h[None,:]
    G=np.zeros((n**3,)*2)                            # projector at far vertex z: U_l -> U_l g
    for g in range(n):
        j=mul[L[:,0],g]*n*n+mul[L[:,1],g]*n+mul[L[:,2],g]; G[np.arange(n**3),j]+=1/n
    T=G@T@G; T=(T+T.T)/2; w,v=np.linalg.eigh(T); w,v=w[::-1],v[:,::-1]; om=v[:,0]; om=om*np.sign(om.sum())
    M=-np.log(w[1]/w[0]); lab=P(0,1); O=np.zeros((n**3,n)); O[np.arange(n**3),lab]=om; p=(O**2).sum(0)
    C=v.T@O
    print(name,'bt',bt,'bs',bs,'M=%.3f'%M,'P(1)=%.2f'%p[0],' xi=%.2f'%(1/M))
    for r in (1,2,3,4,6):
        J=(C*((w/w[0])**r)[:,None]).T@C; I=(J*np.log(np.maximum(J,1e-300)/np.outer(p,p))).sum()
        chi2=(J**2/np.outer(p,p)).sum()-1
        f=np.arange(n)!=0; Jf=J[np.ix_(f,f)]/J[np.ix_(f,f)].sum()
        inv_hit=sum(Jf[a-1,inv[a]-1] for a in range(1,n)); base=sum(p[a]*p[inv[a]] for a in range(1,n))/p[1:].sum()**2
        print('  r=%d I=%.2e chi2=%.2e bound=%.2e  P(inverse|both flux)=%.3f chance=%.3f'%(r,I,chi2,(n-1)*np.exp(-2*M*r),inv_hit,base))
if __name__=='__main__':
    for a in [('s3',1.,1.),('s3',2.,1.),('s3',3.,1.),('q8',1.5,1.),('q8',2.5,1.)]: run(*a)
