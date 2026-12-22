import sys,time
from classical import *
torch.set_num_threads(2)
for kind,p,sig in (('uniform',.3,.1),('uniform',.5,.1),('hetero',.4,.15),('coherent',.4,.15)):
    U,A,Om,out=graphs(48,50,torch.Generator().manual_seed(1),kind,16,p,sig); t=time.time(); R={}
    R['spectral']=lap(U,A.float()); R['spec+l1']=irls(U,A,R['spectral'],'l1',[0],20)
    for nm,sc in (('gm',(1.,.5,.3)),('welsch',(1.,.6,.4))): R['spec+'+nm]=irls(U,A,R['spectral'],nm,sc)
    s,_,_=cemp(U,A,(1,2,4,8,16)); R['cemp']=lap(U,A*torch.exp(-20*s)+1e-6*A); R['cemp+gm']=irls(U,A,R['cemp'],'gm',(.5,.3)); R['cemp+welsch']=irls(U,A,R['cemp'],'welsch',(.6,.4))
    R['oracle: inliers known']=irls(U,A&~out,lap(U,(A&~out).float()+1e-6),'l1',[0],20)
    print(kind,p,sig,'true outlier share %.2f'%(out.sum()/A.sum()).item(),'| mean angle (deg):',' '.join(f'{k} {err(v,Om)[0].mean():.1f}' for k,v in R.items()),f'[{time.time()-t:.0f}s]',flush=True)
