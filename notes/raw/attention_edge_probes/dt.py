import sys,torch; sys.argv=['x']; sys.path.insert(0,'scripts')
import variational_headroom as H
torch.set_num_threads(4)
def z(o): return (o-o.mean())/o.std()
d=torch.load(H.HS,weights_only=False); G=z(d['gelt_obar'].double()); B=H.unit(d['Obar_basis'].double()); n=len(G)
print('HS',n,'skewness of the net, cubed-mean',(G**3).mean().item(),'kurt',(G**4).mean().item()-3)
H.BLOCK=n//200
v0=H.ground_vector(H.corr_mat(B,1),1e-10); e0=z(torch.einsum('k,knt->nt',v0,B)); 
sets={'net':G[None],'net+net^2':torch.stack([G,z(G*G)]),'net+net^2+net^3':torch.stack([G,z(G*G),z(G**3)]),
 'classical4':B,'classical4+e0^2':torch.cat([B,z(e0*e0)[None]]),'classical4 U net':torch.cat([B,G[None]]),'classical4 U net + net^2':torch.cat([B,G[None],z(G*G)[None]])}
ref={}
def f(m):
    out=[]
    for S in sets.values(): 
        C=H.crossfit(S[:,m],1e-10); out+= [H.loss_of(C), -torch.log(C[1]/C[0])]
    L=torch.stack(out); return torch.cat([L,(L[2]-L[0])[None],(L[4]-L[0])[None],(L[8]-L[6])[None],(L[12]-L[10])[None]])
v,e=H.jackknife(f,n,n//40)
for i,k in enumerate(sets): print(f'  {k:26s} L {v[2*i]:+.5f}({e[2*i]:.5f})  E(1) {v[2*i+1]:.5f}({e[2*i+1]:.5f})')
for k,i in (('net^2 on net',-4),('net^2,^3 on net',-3),('e0^2 on classical4',-2),('net^2 on classical4 U net',-1)): print(f'  dL {k:28s} {v[i]:+.5f} +- {e[i]:.5f}')
H.BLOCK=10; rows=[]
for ens,tag in H.ENS.items():
    F=torch.load(f'dumps/su2_fair_fight_obars_{ens}.pt',weights_only=False)['bases']['full'].double(); F=H.unit(F)
    def g(m):
        X=F[:,m]; v=H.gv=H.ground_vector(H.corr_mat(X,1),1e-4); o=z(torch.einsum('k,knt->nt',v,X))
        a=H.loss_of(H.crossfit(X,1e-4)); b=H.loss_of(H.crossfit(torch.cat([X,z(o*o)[None]]),1e-4)); return torch.stack([b-a])
    r=H.jackknife(g,400,10); rows.append(r); print(ens,'dL e0^2 on full',round(r[0].item(),5),'+-',round(r[1].item(),5))
print('combined',H.combine(rows))
