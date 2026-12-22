from zd import *
arm,L,d,p,seed,N,lr=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),float(sys.argv[7]); K=(d-1)//2; dev='mps'; torch.manual_seed(seed); net=Wrap(arm,L,2*K+1,{'conv':64,'attn':80}[arm]).to(dev); par=sum(q.numel() for q in net.parameters()); op=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4); te,ft=zsample(1000,L,d,p,torch.Generator().manual_seed(9)); Xt=feat(ft,d,K).to(dev); B=256; T=N//B; t=time.time(); cur=[]; g=torch.Generator().manual_seed(50+seed)
def ev():
    with torch.no_grad(): return torch.cat([net(Xt[k:k+250]) for k in range(0,1000,250)]).cpu()
for i in range(T):
    op.param_groups[0]['lr']=lr*min(1,(i+1)/200)*(.5*(1+math.cos(math.pi*i/T))+.01); e,f=zsample(B,L,d,p,g); e,f=e.to(dev),f.to(dev); a=2*math.pi*f[:,None]*torch.arange(1,K+1,device=dev)[None,:,None,None]/d; x=torch.cat(((f>0).float()[:,None],torch.cos(a),torch.sin(a)),1); l=F.binary_cross_entropy_with_logits(net(x),(e==0).float()); op.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); op.step()
    if (i+1)%(T//5)==0: cur.append(round(F.binary_cross_entropy_with_logits(ev(),(te==0).float()).item(),4))
lo=ev(); torch.save(net.state_dict(),f'gen_{arm}_{d}_{p}_{seed}.pt'); print(f'RESULT generic Z{d} L{L} p{p} {arm:5s} s{seed} par {par} samples {T*B} lr {lr} CE curve {cur} DECODED {decode_all(lo,te,d):.3f} [{time.time()-t:.0f}s]',flush=True)
