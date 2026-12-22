import sys,time
from hyp import *
torch.set_num_threads(2)
b,obj=sys.argv[1],sys.argv[2]
U=torch.load(f'U_{b}.pt'); tr=[u[:4,:,:,:,:] for u in U]; te=[u[4:] for u in U]
print(b,obj,'thin',stats(te)); 
for mode in ('hyp','static','gate1','gate2','attn'):
    t=time.time(); m=Smear('static' if mode=='hyp' else mode)
    if mode!='hyp':
        op=torch.optim.Adam(m.parameters(),lr=0.12)
        for i in range(30):
            c=[u[i%4:i%4+1] for u in tr]; l=loss(m(c),obj); op.zero_grad(); l.backward(); op.step()
    with torch.no_grad(): s=stats(m(te))
    print(b,obj,mode,{k:round(v,5) for k,v in s.items()},[round(x,2) for x in torch.sigmoid(m.a).tolist()],[[round(y,1) for y in x] for x in m.g.tolist()],round(time.time()-t,1),flush=True)
