"""Can a public model read fibrosis? Korean F0-F4 set (Kaggle rehost of Joo et al. 2023).
Stage and scanner are tied together (F0 only on one, F2/F3 only on the other), so every score is taken inside one scanner,
beside a control that sees brightness only, and by training on one scanner and testing on the other."""
import glob,hashlib,json,os,cv2,numpy as np,torch,timm
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score as auc
D="cuda:0"; seen={}
for f in sorted(glob.glob(os.environ["SMARTLIVA_DATA"]+"/Korean-F0F4/F*/*")): seen.setdefault(hashlib.md5(open(f,"rb").read()).hexdigest(),f)
F=list(seen.values()); A=[cv2.imread(f,0) for f in F]; y=np.array([int(f.split("/")[-2][1]) for f in F]); sc=np.array([{464:0,480:1}.get(a.shape[0],-1) if a.shape in((464,449),(480,640)) else -1 for a in A]); ok=sc>=0; F=[f for f,k in zip(F,ok) if k]; A=[a for a,k in zip(A,ok) if k]; y=y[ok]; sc=sc[ok]
def fan(a): ys,xs=np.where(a>8); return a[np.percentile(ys,.5).astype(int):np.percentile(ys,99.5).astype(int),np.percentile(xs,.5).astype(int):np.percentile(xs,99.5).astype(int)]
C=np.stack([cv2.resize(fan(a),(256,256),interpolation=cv2.INTER_AREA) for a in A]); s=np.stack([cv2.resize(a,(64,64),interpolation=cv2.INTER_AREA) for a in A]).astype(np.float32).reshape(len(A),-1)
g=np.zeros(len(A),int)
for k in(0,1):
    q=np.where(sc==k)[0]; z=s[q]-s[q].mean(0); z-=z.mean(1,keepdims=True); z/=np.linalg.norm(z,axis=1,keepdims=True); I,J=np.where(z@z.T>=.7); n,l=connected_components(coo_matrix((np.ones(len(I)),(I,J)),shape=(len(q),)*2)); g[q]=l+k*10000; print("scanner",k,"images",len(q),"look-alike groups",n,"largest",np.sort(np.bincount(l))[::-1][:6],"stage",np.bincount(y[q],minlength=5))
mu=torch.tensor([.485,.456,.406],device=D).view(1,3,1,1); sd=torch.tensor([.229,.224,.225],device=D).view(1,3,1,1); feats={}
for name in("vit_small_patch16_dinov3.lvd1689m","vit_base_patch16_dinov3.lvd1689m"):
    m=timm.create_model(name,pretrained=True,num_classes=0,img_size=256).to(D).eval(); o=[]
    with torch.no_grad():
        for i in range(0,len(C),64): h=m.forward_features((torch.tensor(C[i:i+64],device=D).float()[:,None].repeat(1,3,1,1)/255-mu)/sd); o.append(torch.cat([h[:,0],h[:,m.num_prefix_tokens:].mean(1)],1).cpu().numpy())
    feats[name.split(".")[0]]=np.concatenate(o)
feats["control: brightness only"]=np.stack([np.r_[c.mean(),c.std(),np.percentile(c,[5,25,50,75,95])] for c in C])
mk=lambda b:make_pipeline(StandardScaler(),LogisticRegression(C=1 if b else 1e-3,max_iter=2000,class_weight="balanced"))
def ci(Y,S,G):
    r=np.random.default_rng(0); U=np.unique(G); ix={k:np.where(G==k)[0] for k in U}; o=[]
    for _ in range(500):
        i=np.concatenate([ix[k] for k in r.choice(U,len(U))]); 
        if 0<Y[i].sum()<len(i): o.append(auc(Y[i],S[i]))
    return [round(float(v),3) for v in(auc(Y,S),*np.percentile(o,[2.5,97.5]))]
R={}
for nm,X in feats.items():
    b=nm.startswith("control")
    for k,t in((0,2),(0,3),(0,4),(1,1),(1,4)):
        q=np.where(sc==k)[0]; Y=(y[q]>=t).astype(int); S=np.zeros(len(q))
        for r in range(5):
            for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=r).split(q,Y,g[q]): S[te]+=mk(b).fit(X[q][tr],Y[tr]).predict_proba(X[q][te])[:,1]/5
        R[f"{nm} | within scanner {k} | F>={t}"]=ci(Y,S,g[q])
    for a in(0,1):
        q,w=np.where(sc==a)[0],np.where(sc==1-a)[0]; R[f"{nm} | train scanner {a}, test scanner {1-a} | F4"]=ci((y[w]==4).astype(int),mk(b).fit(X[q],y[q]==4).predict_proba(X[w])[:,1],g[w])
json.dump(R,open("fibrosis.json","w"),indent=1)
for k,v in R.items(): print(v,k)
