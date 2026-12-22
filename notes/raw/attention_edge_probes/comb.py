import sys,torch; sys.argv=['x']; sys.path.insert(0,'scripts')
import variational_headroom as H
torch.set_num_threads(4)
L=lambda f: torch.load(f,weights_only=False,map_location='cpu')
S='dumps/best_glueball_gelt_sm0-2-4-6'
full=H.unit(L('dumps/su2_fair_fight_obars_run5.pt')['bases']['full'].double())
k4d=L(S+'_k4_test_obars.pt'); k4=k4d['gelt_obars'].double(); k4=k4 if k4.shape[0]<10 else k4.transpose(0,1); k4=H.unit(k4)
n4=H.unit(L(S+'_test_obars.pt')['gelt_obar'].double()[None]); n7=H.unit(L(S+'-8-12-16_test_obars.pt')['gelt_obar'].double()[None])
i1=H.unit(L(S+'_init1_test_obars.pt')['gelt_obar'].double()[None]); i2=H.unit(L(S+'_init2_test_obars.pt')['gelt_obar'].double()[None])
lc=H.unit(L('dumps/p2/best_glueball_lcnn_sm0-2-4-6_p2_test_obars.pt')['gelt_obar'].double()[None])
print('k4',k4.shape,'full',full.shape)
A={'net4 K=1':n4,'3 seeds of net4':torch.cat([n4,i1,i2]),'net4 K=4 span':k4,'net7 K=1':n7,'net7 + K4 span':torch.cat([n7,k4]),'full (35)':full,'full + K4':torch.cat([full,k4]),'full + net7':torch.cat([full,n7]),'full + net7 + K4':torch.cat([full,n7,k4]),'full + L-CNN':torch.cat([full,lc]),'full + net4':torch.cat([full,n4])}
E=lambda C:-torch.log(C[1]/C[0])
def f(m):
    r=[H.crossfit(B[:,m],1e-4) for B in A.values()]; l=torch.stack([H.loss_of(c) for c in r]); e=torch.stack([E(c) for c in r]); j=list(A).index('full (35)')
    return torch.cat([l,e,l-l[j],e-e[j]])
v,e=H.jackknife(f,400,10); K=len(A)
for i,k in enumerate(A): print(f'{k:20s} L {v[i]:+.4f}({e[i]:.4f}) E0(1) {v[K+i]:.4f} | vs full: dL {v[2*K+i]:+.4f} +- {e[2*K+i]:.4f}   dE0(1) {v[3*K+i]:+.4f} +- {e[3*K+i]:.4f}')
