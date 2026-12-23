from ev import *
print('size / density scaling of the hand recycling, sigma 0.03')
P=par(2*9e-4,1.3*9e-4,Hm=8,cool1=5)
for L,N in ((8,4),(16,16),(24,36),(32,64),(16,24),(16,32)):
    nc=60 if L<24 else 20; fs=[make(500000+s,L,N,.03) for s in range(nc)]; t=time.time(); o=np.array([(peel2(f,m,par(2*9e-4,1.3*9e-4,Hm=8,cool0=20,cool1=5))[1]==mt)[mt>=0].mean() for f,T,m,mt in fs]); ms=(time.time()-t)/nc*1e3
    print(f'L {L} N {N} density {2*N/L/L:.3f}: peel decoded {(o==1).mean():.2f} pairs {o.mean():.3f} {ms:.1f} ms = {ms/L/L*1e3:.0f} us/site',flush=True)
