# the library against today's dense probe code, on the same graphs and with the same trained weights
import sys; sys.path.insert(0,'.')
import torch,data,classical,tri,hard,mc2
from gelt import sync as S
torch.set_num_threads(4); g=torch.Generator().manual_seed(5); U,A,Om,out=data.graphs(24,40,g,'uniform',16,.6,.1); geo=S.graph_geometry(A)
b=torch.arange(24)[:,None,None]; x=torch.arange(40)[None,:,None]; V=U[b,x,geo.nbr]*geo.mask[...,None]; pick=lambda M:M[b,x,geo.nbr]*geo.mask
d=lambda a,b:'%.1e'%(a-b).abs().max().item()
print('reverse links',d(S.on_links(V,geo.rev)*geo.mask[...,None],S.qdag(V)))
print('cemp',d(S.cemp(V,geo),pick(classical.cemp(U,A,(1,2,4))[0])),'loop weights',d(S.loop_weights(V,geo,.3,5),pick(tri.tricount(U,A,.3,5))))
ph,K=hard.prep(U,A); st=S.starts(V,geo); print('starts (iters differ for two of them: 120 here, 120 there)',[d(ph[:,:,c],st[:,:,c]) for c in range(4)])
r=S.irls(V,ph[:,:,0],geo,'welsch',S.schedule(1.4,.35,10)); q=classical.irls(U,A,ph[:,:,0],'welsch',S.schedule(1.4,.35,10),4); print('irls',d(r,q),'angles',S.angles(r,Om).mean().item(),data.err(q,Om)[0].mean().item())
for arm in ('attn','loops'):
    o=hard.Net(arm); w=torch.load(f'hard_uniform_{arm}_0.pt'); o.load_state_dict(w); n=S.FrameNet(arm); n.load_state_dict(w)
    with torch.no_grad(): u=o(U,A,ph,K)[-1]; v=n(V,geo,ph,S.loop_angles(V,geo))[-1]
    print(arm,'same weights: max |d phi| %s  median %.1e | error %.2f vs %.2f'%(d(u,v),(u-v).abs().median(),S.angles(v[:,:,0],Om).mean(),data.err(u[:,:,0],Om)[0].mean()), '| loss',S.frame_loss([v],Om).item())
m=S.metropolis(V,geo,r,.6,.1,300,torch.Generator().manual_seed(1)); print('metropolis 300: %.2f'%S.angles(m,Om).mean(),'probe chain %.2f'%data.err(mc2.chain(U,A,Om,r,.6,.1,300),Om)[0].mean())
