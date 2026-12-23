# fresh 6^4 configurations; taste-trained arms against the STATIC FRONTIER (same net, more/less smoothing), two yardsticks of smoothing
import sys,io,contextlib; sys.argv=['x','2.4','0','static','0']
src=open('ttrain.py').read().split("U=torch.load(f'U_tr_")[0]; exec(src)
B=36; t=time.time(); T=ens(2.4,L=L,B=B,n=50,seed=991)
def mk(mode,sd,edit=None):
    m=Smear(mode); m.load_state_dict(torch.load(f'mt_2.4_{mode}_{sd}.pt'))
    with torch.no_grad():
        if edit: edit(m)
    return m.eval()
def sc(d): return lambda m:m.a.add_(d)
def noself(m): m.g[:,:2]=0
def nostap(m): m.g[:,2:]=0
A={'static_1':mk('static',1),'static-':mk('static',1,sc(-.25)),'static+':mk('static',1,sc(.25)),'gate2_0':mk('gate2',0),'gate2_1':mk('gate2',1),'attn_0':mk('attn',0),'attn_1':mk('attn',1),'attn_1 no staple score':mk('attn',1,nostap)}
print('g attn_1',[[round(y,2) for y in x] for x in A['attn_1'].g.tolist()],'attn_0',[[round(y,2) for y in x] for x in A['attn_0'].g.tolist()])
with torch.no_grad():
    V2=load(2.4,'hyp2')(T); nus=[nu_of(low([v[c] for v in V2])) for c in range(B)]; Z={}
    for k,f in A.items():
        V=f(T); W=loops(V,3); W={a:v.mean().item() for a,v in W.items()}; c22=-math.log(W[2,2]*W[1,1]/W[1,2]**2); c12=-math.log(W[1,2]/W[1,1])
        Z[k]=((1-W[1,1]),c22,np.array([[z@low([v[c] for v in V]) for z in coef(n)] for c,n in enumerate(nus)]))
rat=lambda s:s[:,0].mean()/s[:,1].mean(); I=np.random.default_rng(0).integers(0,B,(1000,B))
def fr(j,i):  # static frontier: log ratio linear in yardstick j through the three static points
    xs=[Z[q][j] for q in('static-','static_1','static+')]; ys=[math.log(rat(Z[q][2][i])) for q in('static-','static_1','static+')]; return np.polyfit(xs,ys,1)
al=np.arange(B)
for k,(mp,c,s) in Z.items():
    o=[]
    for j,nm in((0,'1-P'),(1,'chi22')):
        f=lambda i:math.log(rat(s[i]))-np.polyval(fr(j,i),Z[k][j]); d=[f(i) for i in I]; o.append(f'vs static frontier at equal {nm}: {100*f(al):+.1f}+-{100*np.std(d):.1f}%')
    g=[math.log(rat(s[i])/rat(Z['gate2_1'][2][i])) for i in I]
    print(f'{k:24s} 1-P {mp:.4f} chi22 {c:.4f} ratio {rat(s):.3f}',*o,f'raw vs gate2_1 {100*math.log(rat(s)/rat(Z["gate2_1"][2])):+.1f}+-{100*np.std(g):.1f}%',f'{time.time()-t:.0f}s',flush=True)
