from ev import *
print('tuning the hand recycling (seeds 70000+): variance scale, temperature of the score, threshold')
for N,sig,nc in ((24,.03,150),(16,.1,150)):
    fs=[make(70000+s,16,N,sig) for s in range(nc)]
    import ev
    for sc in (1,2,4):
        P=par(2*sc*sig**2,1.3*sc*sig**2,Hm=8,cool1=5)
        for T in (1,.6):
            h0=lambda S,T=T: handmat0(T*S)
            if 'handmat0' not in globals(): globals()['handmat0']=ev.handmat
            ev.handmat=h0
            for thr in (.8,.95,.99):
                o,ms=run(None,fs,P,thr,20); print(N,sig,'s2x',sc,'T',T,'thr',thr,f'{(o==1).mean():.3f} {o.mean():.4f} {ms:.1f}ms',flush=True)
            ev.handmat=globals()['handmat0']
