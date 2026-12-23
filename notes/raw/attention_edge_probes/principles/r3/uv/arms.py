from lib import *
import os
def load(b,name):
    """name: hyp_0, rob_0, attn_1 ... ; hyp2 (two HYP steps); flowN (n steps of rho .02 matched), thin"""
    if name=='thin': return lambda U:U
    if name=='hyp2':
        h=Smear('static').eval(); return lambda U:h(h(U))
    if name=='flow': n={2.3:FL[2.3],2.4:FL[2.4]}[b]; return lambda U:stout(U,.05,n)
    if name=='ape': n,al=AP[b]; return lambda U:ape(U,al,n)
    mode,sd=name.rsplit('_',1); m=Smear('static' if mode=='hyp' else mode); m.load_state_dict(torch.load(f'm_{b}_{name}.pt')); return m.eval()
FL={2.3:8,2.4:8}; AP={2.3:(3,.6),2.4:(3,.6)}
