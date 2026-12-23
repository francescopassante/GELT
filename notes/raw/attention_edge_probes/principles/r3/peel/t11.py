from lib import *
print('clean links, Haar SU(2) labels, pairs + triples (one flux splits, each leg 12 hops, no ball cut): exact neutral-cluster recovery')
for N2,N3 in ((16,0),(8,4),(0,8),(8,8),(0,16)):
    ok=[];un=[];nd=C.c_double(0);t=time.time();nc=40
    for s in range(nc):
        l.seed(C.c_uint64(400000+s));f=F();lab=(C.c_int*1024)();l.gen3(f,16,N2,N3,12,lab);lab=np.array(lab)[:256];cl=(C.c_int*1024)();left=l.cluster(f,10,cl,C.byref(nd));cl=np.array(cl)[:256]
        good=[len(set(cl[lab==k]))==1 and (cl==cl[lab==k][0]).sum()==(lab==k).sum() for k in range(N2+N3)];ok.append(np.mean(good));un.append(left)
    ok=np.array(ok);print(f'pairs {N2} triples {N3} fluxes {2*N2+3*N3}: configs {np.mean(ok==1):.2f} clusters {ok.mean():.3f} fluxes left {np.mean(un):.2f} {(time.time()-t)/nc*1e3:.1f} ms',flush=True)
