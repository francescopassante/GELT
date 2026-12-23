import sys,time;from lib import *;from scipy.optimize import minimize
class Ans:
    """psi = sum_{colour perms} head x exp(J2+J3). heads: slater | pf (general Pfaffian over all colours) | tri (Slater of two free three-body orbitals, superset)"""
    def __init__(s,S,head,J):
        s.S,s.h,s.J=S,head,J;V=S.V
        s.perms=[(0,1,2)] if head=='slater' else list(itertools.permutations(range(3)))
        s.c=[S.cfg[:,list(p)] for p in s.perms];off=torch.as_tensor(S.off);wr=torch.as_tensor(S.wr);s.D=[];s.W=[]
        s.n={'slater':0,'pf':6*V,'tri':2*V*V}[head];s.nj={0:0,2:2*V,3:2*V+V*V}[J];s.np=s.n+s.nj
        q=torch.as_tensor(S.cfg.reshape(-1,6));s.dd=off[q[:,:,None],q[:,None,:]]      # R,6,6
        k=np.pi/S.Lx;s.X=torch.as_tensor(S.X*1.);s.k=k
        s.sl=torch.stack([torch.sin(k*(s.X[S.cfg[:,c,0]]-s.X[S.cfg[:,c,1]])) for c in range(3)]).prod(0)
        for c in s.c:
            q=torch.as_tensor(c.reshape(-1,6));s.D.append(off[q[:,:,None],q[:,None,:]]);s.W.append(wr[q[:,:,None],q[:,None,:]])
    def jas(s,j):
        V=s.S.V;D=s.dd;same=j[:V];dif=j[V:2*V];L=0
        for a in range(6):
            for b in range(6):
                if a!=b:L=L+(same if a//2==b//2 else dif)[D[:,a,b]]
        if s.J==3:
            t=j[2*V:]
            for a in(0,1):
                for b in(2,3):
                    for c in(4,5):
                        for x,y,z in itertools.permutations((a,b,c)):L=L+t[D[:,y,x]*V+D[:,z,x]]
        return L
    def psi(s,th):
        V=s.S.V;h=th[:s.n]
        if s.h=='slater':p=s.sl
        elif s.h=='pf':
            p=0;t=h.view(6,V);ty={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
            for D,W in zip(s.D,s.W):
                M={}
                for a in range(6):
                    for b in range(a+1,6):
                        u=ty[(a//2,b//2)];M[a,b]=t[u][D[:,a,b]]*W[:,a,b]
                        if u<3:M[a,b]=M[a,b]-t[u][D[:,b,a]]*W[:,b,a]
                def pf(l):
                    if len(l)==2:return M[l[0],l[1]]
                    return sum((-1)**(i-1)*M[l[0],l[i]]*pf([x for q,x in enumerate(l) if q not in(0,i)]) for i in range(1,len(l)))
                p=p+pf(list(range(6)))
        else:
            p=0;fr,fi=h.view(2,V*V)
            for c,D,W in zip(s.c,s.D,s.W):
                x=s.X[torch.as_tensor(c[:,0])]*s.k;cs,sn=torch.cos(x),torch.sin(x);O={}
                for a in(0,1):
                    for b in(0,1):
                        for e in(0,1):
                            ii=D[:,2+b,a]*V+D[:,4+e,a];w=W[:,2+b,a]*W[:,4+e,a];r,i=fr[ii]*w,fi[ii]*w
                            O[a,b,e]=(cs[:,a]*r-sn[:,a]*i,sn[:,a]*r+cs[:,a]*i)
                for b in(0,1):
                    for e in(0,1):
                        A=O[0,b,e];B=O[1,1-b,1-e];p=p+(-1)**(b+e)*(A[0]*B[1]-A[1]*B[0])
        if s.J:
            l=s.jas(th[s.n:]);p=p*torch.exp(l-l.detach().max())
        return p
    def init(s,rng,near=True):
        V=s.S.V;th=np.zeros(s.np);dx=np.arange(V)//s.S.Ly
        if s.h=='pf':   # Slater point: bb,rr,gg = sin(k d)/2 (Pf = product) + pairing noise
            for u in range(3):th[u*V:(u+1)*V]=np.sin(s.k*dx)/2
            th[3*V:6*V]=rng.normal(size=3*V)*(.1 if near else 1)
        if s.h=='tri':  # e+ e+ e- : f = exp(i k (dg-db)) + noise
            a,b=np.divmod(np.arange(V*V),V);z=np.exp(1j*s.k*(dx[a]-dx[b]));q=.1 if near else 1
            th[:s.n]=np.concatenate([z.real,z.imag])*(1 if near else 0)+q*rng.normal(size=s.n)
        return th
    def fit(s,A,starts,tmax,it=600):
        w=s.S.w;best=(9e9,None);t0=time.time()
        def f(x):
            if time.time()-t0>tmax:raise TimeoutError
            t=torch.tensor(x,requires_grad=True);E=HApply.apply(s.psi(t),A,w);E.backward();g=t.grad.numpy()
            if not np.isfinite(E.item()) or not np.isfinite(g).all():return 1e3,np.zeros_like(x)
            nonlocal best
            if E.item()<best[0]:best=(E.item(),x.copy())
            return E.item(),g
        n=0;lim=0
        for x in starts:
            try:r=minimize(f,x,jac=True,method='L-BFGS-B',options=dict(maxiter=it,maxfun=it*2,maxcor=30,ftol=1e-13,gtol=1e-8));n+=r.nit
            except TimeoutError:lim=1;break
        return best[0],best[1],n,time.time()-t0,lim
