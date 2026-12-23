# 2D U(1)+Wilson with topology: is log|det| (and lowest |lambda(H_W)|) a static functional? Exact quenched sampling.
import numpy as np,time,sys
L=int(sys.argv[1]);beta=float(sys.argv[2]);m0=float(sys.argv[3]);tmax=float(sys.argv[4]);t0=time.time()
src=open('/private/tmp/claude-501/s/730608232883/scratchpad/sampling/schwinger.py').read().split("base=np.zeros")[0]
src=src.split("\n");src=[l for l in src if not l.startswith("L=")]
V=L*L;l=2;ncfg=0;rng=np.random.default_rng(L)
code="\n".join(src).replace("rng=np.random.default_rng(1); t0=time.time()","");exec(code)
Y=[];X=[];Q=[];resp=[];lam=[];F_=[]
g5=np.kron(np.eye(V),np.diag([1,-1]))
while time.time()-t0<tmax:
    A=sample();M=D(A);F=plaq(A);q=round(F.sum()/2/np.pi);Y.append(np.linalg.slogdet(M)[1]);Q.append(q);F_.append(F)
    if len(resp)<150:
        Mi=np.linalg.inv(M).reshape(V,2,V,2);J=[]
        for a in range(2):   # d logdet/dA_a(x) = Re tr[M^-1 dM]
            y=np.roll(I,-1,a).ravel();x=I.ravel();u=np.exp(1j*A[a]).ravel();sg=np.where(np.indices((L,L))[0].ravel()==L-1,-1,1) if a==0 else 1
            g=[s1,s2][a];f=np.einsum('vij,ji->v',Mi[y,:,x,:],-.5*(one-g))*1j*u*sg;b=np.einsum('vij,ji->v',Mi[x,:,y,:],-.5*(one+g))*(-1j)*u.conj()*sg
            J.append((f+b).real.reshape(L,L))
        # check envelope once
        if not resp:
            B=A.copy();B[0,1,1]+=1e-5;print("fd check",(np.linalg.slogdet(D(B))[1]-Y[-1])/1e-5,J[0][1,1])
        resp.append(np.array(J));w=np.linalg.eigvalsh(g5@M);lam.append(abs(w).min())
F=np.array(F_);Y=np.array(Y);Q=np.array(Q);n=len(Y);lat=np.arange(L)
def quad(G,name):
    f=np.fft.fft2(G);ac=np.fft.ifft2(abs(f)**2).real # sum_x G_x G_{x+r}
    out={}
    for i in range(L//2+1):
        for j in range(i+1):
            out[(i,j)]=ac[:,i,j]+ac[:,j,i]+ac[:,i,-j]+ac[:,j,-i]
    return out
q2=quad(np.sin(F),'s');loc=[np.cos(F).sum((1,2)),np.cos(2*F).sum((1,2))]
def fit(cols):
    X=np.stack(cols,1);X=(X-X.mean(0))/X.std(0);y=Y-Y.mean();p=np.zeros(n);k=np.arange(n)%5
    for f in range(5):
        a=k!=f;XX=np.c_[np.ones(n),X];w=np.linalg.solve(XX[a].T@XX[a]+1e-3*a.sum()*np.diag([0]+[1]*X.shape[1])*1e-2,XX[a].T@y[a]);p[~a]=XX[~a]@w
    return 1-((y-p)**2).sum()/(y**2).sum()
near=[q2[k] for k in q2 if k!=(0,0) and max(k)<=2];far=[q2[k] for k in q2 if k!=(0,0)]
print(f"L={L} beta={beta} m0={m0} n={n} t={time.time()-t0:.0f} Q2={np.mean(Q**2):.2f} sd logdet {Y.std():.3f}")
print("CV R2 plaquettes",fit(loc),"| + static pairs r<=2",fit(loc+near),"| + static pairs all r",fit(loc+far),"| +|Q|,Q^2",fit(loc+far+[abs(Q)*1.,Q**2*1.]),"| plaq+|Q|,Q2",fit(loc+[abs(Q)*1.,Q**2*1.]))
R=np.array(resp).reshape(len(resp),-1);R=abs(R);pp=R/R.sum(1,keepdims=True);print("response participation / 2V",np.mean(1/(pp**2).sum(1))/(2*V));f=R/np.linalg.norm(R,axis=1,keepdims=True);K=f@f.T
print("cos overlap |resp| between configs",K[np.triu_indices(len(K),1)].mean())
# response as static linear functional of sin F : J_mu(x)=sum_r k_mu(r) sinF(x+r)
J=np.array(resp);nr=len(J);sF=np.fft.fft2(np.sin(F[:nr]));h=nr//2
num=0;den=0
for a in range(2):
    Jf=np.fft.fft2(J[:,a]);k=(Jf[:h]*sF[:h].conj()).sum(0)/((abs(sF[:h])**2).sum(0)+1e-9);p=k*sF[h:];num+=(abs(Jf[h:]-p)**2).sum();den+=(abs(Jf[h:])**2).sum()
print("held-out R2 of the FULL response map from one static linear kernel on sin F:",1-num/den)
