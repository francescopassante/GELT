import sys; sys.path.insert(0,'scripts')
from sync_common import *; from gelt.sync import *
torch.set_num_threads(1); name,p,N=sys.argv[1],float(sys.argv[2]),24; geo,U,Om,bad,_=held_out(name,'test',p,N,'cpu'); g=torch.Generator().manual_seed(1); st=starts(U,geo); c=irls(U,st[:,:,0],geo,'welsch',schedule(3.,.25)); f=lambda x:'%.1f±%.1f'%(angles(x,Om).mean(),angles(x,Om).std()/N**.5)
def ll(phi): m=qmul(U,at_neighbours(phi,geo.nbr)); return (log_likelihood(angle(m,phi[:,:,None].expand_as(m)),p,.1)*geo.mask).sum((1,2))/2
out=[f'{name} p {p}: irls {f(c)} |']
for k in (400,2500): out.append(f'truth{k} {f(metropolis(U,geo,Om,p,.1,k,g,anneal=False))}')
for k in (400,2500): x=metropolis(U,geo,c,p,.1,k,g); out.append(f'annealed{k} {f(x)}')
for k in (400,2500): x=metropolis(U,geo,c,p,.1,k,g,anneal=False); out.append(f'cold{k} {f(x)}')
print(' '.join(out),flush=True)
