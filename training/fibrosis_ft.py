"""Second try at fibrosis (3.8.0): fine-tune a whole network, with random changes of look so it cannot lean on the scanner.
Korean F0-F4 set. Train on one scanner, test F4 on the other. Tissue inside the liver outline only.
  python fibrosis_ft.py data | train SCANNER SEED | score      (outline.npz-style cache o2.npz gives other hospitals' images for the frequency mix)"""
import glob,hashlib,json,os,sys,cv2,numpy as np,torch,torch.nn.functional as F,timm; D="cuda"; S=256
def data():
    sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"../backend")); from src.models.segmentation.seg_contour import predict_mask; from PIL import Image; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    seen={}; [seen.setdefault(hashlib.md5(open(f,"rb").read()).hexdigest(),f) for f in sorted(glob.glob(os.environ["SMARTLIVA_DATA"]+"/Korean-F0F4/F*/*"))]; X=[];y=[];sc=[];t=[];m_=[]
    for f in seen.values():
        a=cv2.imread(f,0); k={(464,449):0,(480,640):1}.get(a.shape)
        if k is None: continue
        m=(predict_mask(Image.fromarray(a).convert("RGB"))==1); m=m.astype(np.uint8); n=cv2.erode(m,np.ones((9,9),np.uint8))
        if n.mean()<.03: ys,xs=np.where(a>8); n=np.zeros_like(m); n[ys.min():ys.max(),xs.min():xs.max()]=1
        ys,xs=np.where(n); b=(a*n)[ys.min():ys.max()+1,xs.min():xs.max()+1]; w=n[ys.min():ys.max()+1,xs.min():xs.max()+1]; q=max(b.shape); z=lambda c,i:cv2.resize(cv2.copyMakeBorder(c,0,q-c.shape[0],0,q-c.shape[1],cv2.BORDER_CONSTANT,value=0),(S,S),interpolation=i)
        X.append(z(b,cv2.INTER_AREA)); m_.append(z(w,cv2.INTER_NEAREST)); y.append(int(f.split("/")[-2][1])); sc.append(k); t.append(cv2.resize(a,(64,64),interpolation=cv2.INTER_AREA).astype(np.float32).ravel())
    sc=np.array(sc); y=np.array(y); t=np.stack(t); g=np.zeros(len(y),int)
    for k in(0,1): q=np.where(sc==k)[0]; z=t[q]-t[q].mean(0); z-=z.mean(1,keepdims=True); z/=np.linalg.norm(z,axis=1,keepdims=True); I,J=np.where(z@z.T>=.7); g[q]=connected_components(coo_matrix((np.ones(len(I)),(I,J)),shape=(len(q),)*2))[1]+k*10000; print("scanner",k,"stages",np.bincount(y[q],minlength=5),"groups",len(set(g[q])))
    np.savez("fib_ft.npz",X=np.stack(X),M=np.stack(m_),y=y,sc=sc,g=g)
def look(x,m,o):
    """Random look: another hospital's low-frequency strength, brightness curve, blur, speckle. Only tissue is kept."""
    n=len(x); u=lambda a,b:a+(b-a)*torch.rand(n,1,1,1,device=D); f=torch.fft.fft2(x); h=torch.fft.fft2(o); r=torch.fft.fftfreq(S,device=D); d=((r[:,None]**2+r[None]**2).sqrt()<.12)[None,None]*u(0,1)*(u(0,1)<.7); x=torch.fft.ifft2((f.abs()*(1-d)+h.abs()*d)*torch.exp(1j*f.angle())).real.clamp(1e-4,1)
    x=x**u(.5,2)*u(.6,1.5); s=int(np.random.choice([1,1,2,3])); x=F.interpolate(F.avg_pool2d(x,s),S,mode="bilinear") if s>1 else x; return ((x*(1+torch.randn_like(x)*u(0,.25))+torch.randn_like(x)*u(0,.05)).clamp(0,1))*m
def fix(x,m): c=m.sum((2,3),keepdim=True).clamp(min=1); a=(x*m).sum((2,3),keepdim=True)/c; s=(((x-a)**2*m).sum((2,3),keepdim=True)/c).sqrt()+1e-3; return ((x-a)/s*m).repeat(1,3,1,1)
def train(k,seed):
    torch.manual_seed(seed); np.random.seed(seed); Z=np.load("fib_ft.npz"); T=lambda a:torch.tensor(a).to(D); X,M=T(Z["X"])[:,None].float()/255,T(Z["M"])[:,None].float(); y=Z["y"]==4; q=Z["sc"]==k; O=T(np.load("o2.npz")["X"][...,0] if np.load("o2.npz")["X"].ndim==4 else np.load("o2.npz")["X"]).float()[:,None]/255; tr=np.where(q)[0]; w=np.where(y[tr],.5/y[tr].mean(),.5/(1-y[tr].mean())); w/=w.sum(); Y=T(y.astype(np.float32))
    m=timm.create_model("resnet34",pretrained=True,num_classes=1,drop_rate=.3).to(D); bs=64; st=max(len(tr)//bs,20); E=12; o=torch.optim.AdamW(m.parameters(),2e-4,weight_decay=.1); c=torch.optim.lr_scheduler.OneCycleLR(o,2e-4,E*st)
    for e in range(E):
        m.train()
        for _ in range(st):
            i=T(np.random.choice(tr,bs,p=w)); x,t=X[i],M[i]; a=(torch.rand(bs,device=D)-.5)*.8; z=1+(torch.rand(bs,device=D)-.5)*.6; fl=(torch.rand(bs,device=D)<.5).float()*2-1; A=torch.zeros(bs,2,3,device=D); A[:,0,0]=a.cos()*z*fl; A[:,0,1]=-a.sin()*z; A[:,1,0]=a.sin()*z*fl; A[:,1,1]=a.cos()*z; G=F.affine_grid(A,x.shape,align_corners=False); x,t=F.grid_sample(x,G,align_corners=False),F.grid_sample(t,G,mode="nearest",align_corners=False)
            with torch.autocast("cuda",torch.bfloat16): l=m(fix(look(x,t,O[torch.randint(len(O),(bs,),device=D)]),t))
            loss=F.binary_cross_entropy_with_logits(l.float()[:,0],Y[i]*.9+.05); o.zero_grad(); loss.backward(); o.step(); c.step()
    m.eval(); te=np.where(~q)[0]
    with torch.no_grad(): s=np.concatenate([m(fix(X[j],M[j])).float()[:,0].cpu().numpy() for j in np.array_split(te,20)]); str_=np.concatenate([m(fix(X[j],M[j])).float()[:,0].cpu().numpy() for j in np.array_split(tr,20)])
    from sklearn.metrics import roc_auc_score as auc; np.savez(f"fib_ft_{k}_{seed}.npz",te=te,s=s); print("train",k,"seed",seed,"AUROC on its own training images",round(auc(y[tr],str_),3),"other scanner",round(auc(y[te],s),3),flush=True)
def score():
    from sklearn.metrics import roc_auc_score as auc; Z=np.load("fib_ft.npz"); y,g=Z["y"]==4,Z["g"]; R={}
    for k in(0,1):
        P=[np.load(f"fib_ft_{k}_{s}.npz") for s in range(3)]; te=P[0]["te"]; Y,G=y[te],g[te]; m=np.mean([p["s"] for p in P],0); r=np.random.default_rng(0); U=np.unique(G); ix={u:np.where(G==u)[0] for u in U}; b=[]
        for _ in range(500):
            i=np.concatenate([ix[u] for u in r.choice(U,len(U))])
            if 0<Y[i].sum()<len(i): b.append(auc(Y[i],m[i]))
        R[f"scanner_{k}_to_{1-k}"]=dict(seeds=[round(auc(Y,p["s"]),3) for p in P],average_of_seeds=[round(float(v),3) for v in(auc(Y,m),*np.percentile(b,[2.5,97.5]))],images=len(te),F4=int(Y.sum()))
    json.dump(R,open("fib_ft.json","w"),indent=1); print(json.dumps(R,indent=1))
if __name__=="__main__": a=sys.argv; {"data":data,"train":lambda:train(int(a[2]),int(a[3])),"score":score}[a[1]]()
