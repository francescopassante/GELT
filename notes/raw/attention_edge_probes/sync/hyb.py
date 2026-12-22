import sys; sys.path.insert(0,'scripts')
from sync_common import *; from gelt.sync import *
torch.set_num_threads(1); p=float(sys.argv[1]); R={}
nets={a:FrameNet(a) for a in ('attn','loops')}; [n.load_state_dict(torch.load(f'hard_uniform_{a}_0.pt')) for a,n in nets.items()]
def frames(a,U,geo):
    with torch.no_grad(): return torch.cat([nets[a](U[s],geo[s],starts(U[s],geo[s]),loop_angles(U[s],geo[s]))[-1][:,:,0] for s in chunks(len(U),32)])
geo,U,Om,_,_=held_out('graph40','tune',p,96,'cpu'); T={a:tune_irls(U,geo,Om,frames(a,U,geo)[:,:,None],keep=1)[0] for a in nets}; st=tune_irls(U,geo,Om,starts(U,geo))
geo,U,Om,_,_=held_out('graph40','test',p,256,'cpu'); g=starts(U,geo); R['irls']=angles(run_irls(U,geo,g,st[0]),Om); R['starts12']=angles(multi_start(U,geo,g,st),Om)
for a in nets: x=frames(a,U,geo); R[a]=angles(x,Om); R[a+'+irls']=angles(run_irls(U,geo,x[:,:,None],T[a]),Om)
print(f'p {p}',' '.join(f'{k} {v.mean():.1f}' for k,v in R.items()),'| attn - (loops+irls) %.1f +- %.1f'%((R['attn']-R['loops+irls']).mean(),(R['attn']-R['loops+irls']).std()/16),'| attn - starts12 %.1f +- %.1f'%((R['attn']-R['starts12']).mean(),(R['attn']-R['starts12']).std()/16),flush=True)
