import hard
from classical import *
torch.manual_seed(0); g=torch.Generator().manual_seed(2); U,A,Om,_=graphs(4,40,g,'uniform',16,.5,.1); O=nrm(torch.randn(4,40,4,generator=g)); V=mul(mul(O[:,:,None],U),dag(O)[:,None]); V=torch.where(A[...,None],V,torch.zeros(()))
ph,K=hard.prep(U,A); _,K2=hard.prep(V,A); ph2=mul(O[:,:,None],ph); print('loop kernels |dK| %.1e'%(K-K2).abs().max())
for arm in ('conv','loops','attn'):
    n=hard.Net(arm); 
    for q in n.e: torch.nn.init.normal_(q[-1].weight,std=.3)
    with torch.no_grad(): a=n(U,A,ph,K)[-1]; b=n(V,A,ph2,K2)[-1]
    print(arm,'|phi(U^O) - O phi(U)| %.1e'%(b-mul(O[:,:,None],a)).abs().max())
