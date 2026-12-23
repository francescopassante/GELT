import numpy as np, torch
FILES=['d12_light.npz','d12_light_3.npz','d12_light_4.npz','d12_light_5.npz']   # the last file is the test set
def load():
    D=[np.load(f) for f in FILES]
    F=np.concatenate([d['F'] for d in D]).astype(np.float32); P=np.concatenate([d['P'] for d in D]).astype(np.float32)
    Q=np.concatenate([d['Q'] for d in D]).astype(np.float32); Y=np.concatenate([d['Y'] for d in D])
    n=len(Y); te=np.arange(n-6000,n); va=np.arange(n-12000,n-6000); tr=np.arange(0,n-12000)
    mu,sd=Y[tr].mean(),Y[tr].std(); y=((Y-mu)/sd).astype(np.float32)
    X=np.stack([np.sin(F),np.cos(F)],1)
    th0,th1=P[:,0,0],P[:,1,0]
    g=np.stack([np.cos(th0),np.sin(th0),np.cos(th1),np.sin(th1),np.abs(Q)/2,Q**2/8],1).astype(np.float32)
    return F,P,Q,y,X,g,tr,va,te
