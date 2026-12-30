"""Liver position as mAP: the rectangle around the outline against the rectangle around the drawn liver (project goal 4).
Run it after outline_wide.py: liver_box.py wide_szu_1.pt wide_s_0.pt wide_s_1.pt. The last two never saw Zenodo 7272660."""
import json,sys,numpy as np,torch,segmentation_models_pytorch as smp
Z=np.load("o2.npz"); te=np.isin(Z["p"],json.load(open("outline_split.json"))["test_patients"]); D="cuda"; mu=torch.tensor([.485,.456,.406],device=D).view(1,3,1,1); sd=torch.tensor([.229,.224,.225],device=D).view(1,3,1,1)
def boxes(m): 
    r=[]
    for a in m: ys,xs=np.where(a); r.append([xs.min(),ys.min(),xs.max()+1,ys.max()+1] if len(ys) else [0]*4)
    return np.array(r,float)
def run(w,X):
    m=smp.Unet("resnet34",encoder_weights=None,classes=3).to(D); m.load_state_dict(torch.load(w,map_location=D)); m.eval(); B=[];C=[]
    with torch.no_grad():
        for i in range(0,len(X),128):
            p=m((torch.tensor(X[i:i+128],device=D).permute(0,3,1,2).float()/255-mu)/sd).float().softmax(1); l=p.argmax(1)==1; C.append(((p[:,1]*l).sum((1,2))/l.sum((1,2)).clamp(min=1)).cpu().numpy()); B.append(boxes(l.cpu().numpy()))
    return np.concatenate(B),np.concatenate(C)
def ap(B,C,G,cut):
    has=G[:,2]>0; k=np.flatnonzero(B[:,2]>0); k=k[np.argsort(-C[k],kind="stable")]; b,g=B[k],G[k]; iw=np.clip(np.minimum(b[:,2],g[:,2])-np.maximum(b[:,0],g[:,0]),0,None); ih=np.clip(np.minimum(b[:,3],g[:,3])-np.maximum(b[:,1],g[:,1]),0,None); a=iw*ih; u=(b[:,2]-b[:,0])*(b[:,3]-b[:,1])+(g[:,2]-g[:,0])*(g[:,3]-g[:,1])-a; ok=has[k]&(a/u>=cut)
    rc=np.cumsum(ok)/has.sum(); pr=np.cumsum(ok)/np.arange(1,len(ok)+1); pr=np.maximum.accumulate(pr[::-1])[::-1]; return float(np.interp(np.linspace(0,1,101),rc,pr,right=0).mean())
def rep(n,w,X,Y,g):
    B,C=run(w,X); G=boxes(Y==1); cuts=np.arange(.5,1,.05); r=np.random.default_rng(0); U=[np.flatnonzero(g==u) for u in np.unique(g)]; bs=[ap(B[k],C[k],G[k],.5) for k in (np.concatenate([U[j] for j in r.integers(len(U),size=len(U))]) for _ in range(300))]
    o=dict(images=len(X),with_liver=int((G[:,2]>0).sum()),groups=len(U),map50=[round(v,3) for v in (ap(B,C,G,.5),*np.percentile(bs,[2.5,97.5]))],map50_95=round(float(np.mean([ap(B,C,G,c) for c in cuts])),3)); print(n,json.dumps(o),flush=True); return o
out=dict(lus=rep("LUS test people",sys.argv[1],Z["X"][te],Z["Y"][te],Z["p"][te]))
for f in sys.argv[2:]: out[f"zenodo_unseen_{f}"]=rep("Zenodo unseen",f,Z["Zx"],Z["Zy"],np.arange(len(Z["Zx"])))
json.dump(out,open("liver_box.json","w"),indent=1)
