from classical import *
Lx,Ly=int(sys.argv[1]),int(sys.argv[2]);Us=[float(x) for x in sys.argv[3].split(',')];V=float(sys.argv[4]);tm=float(sys.argv[5]);arms=sys.argv[6].split(',') if len(sys.argv)>6 else 'slater0,slater2,slater3,pf0,pf2,pf3,tri0,tri2'.split(',')
ns=int(sys.argv[7]) if len(sys.argv)>7 else 2
t0=time.time();S=Sys(Lx,Ly);rng=np.random.default_rng(1);prev={}
print(f'{Lx}x{Ly} reps {S.R} full {S.m**3} V={V}',flush=True)
for U in Us:
    A=S.H(U,V);w,v=S.gs(A);n=S.w*v*v;n/=n.sum()
    print(f'U={U} E0={w[0]:.5f} gap(sector)={w[1]-w[0]:.3f} <trions>={n@S.tri:.3f} <pairs>={n@S.dbl:.3f}',flush=True)
    cur={}
    for a in arms:
        h,J=a[:-1],int(a[-1]);B=Ans(S,h,J)
        if B.np==0:
            p=B.psi(torch.zeros(0)).numpy();E=p@(A@p)/(S.w@p**2);nit=0;tt=0;lim=0
        else:
            st=[B.init(rng)]+([prev[a]] if a in prev else [])+[B.init(rng,False)*(1 if B.n else 0) for _ in range(ns-1 if B.n else 0)]
            for g in (h+'2',h+'0'):      # warm start from the smaller ansatz of the same head, or the Jastrow of the Slater
                if g in cur and g!=a:
                    q=np.zeros(B.np);q[:len(cur[g])]=cur[g];st.insert(0,q);break
            else:
                if J and 'slater2' in cur and h!='slater':st[0][B.n:B.n+2*S.V]=cur['slater2'][:2*S.V]
            E,x,nit,tt,lim=B.fit(A,st,tm);prev[a]=cur[a]=x;p=B.psi(torch.tensor(x)).numpy()
        ov=(S.w*p*v).sum()**2/(S.w@p**2)/(S.w@v**2)
        print(f'   {a:8s} par {B.np:4d} relerr {(E-w[0])/abs(w[0]):.2e}  dE/gap {(E-w[0])/(w[1]-w[0]):.3f}  infid {1-ov:.2e}  it {nit} {tt:.1f}s{"*" if lim else ""}',flush=True)
print('total',time.time()-t0)
