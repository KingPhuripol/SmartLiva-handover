"""Two ideas for naming lesions better (3.9.0, not used). Run after lesion_mask.py and lesion_seg_arm.py:
lesion_type.py feat, score    a linear type reader on frozen DINOv3-L features of the box crop
lesion_type.py seg K          boxes of RF-DETR-Seg-S for folds 0 to 4
lesion_type.py fuse           both lesion models averaged, with and without the reader"""
import sys,json,numpy as np,torch; sys.argv,a=[sys.argv[0]],sys.argv; import lesion_mask as M; from PIL import Image
C,FO,FS=M.C,M.FO,M.FS; g=np.array(M.IX["group"]); D="cuda"
def pboxes(k): z=np.load(f"lesion/box_{k}.npz"); s=np.r_[0,np.cumsum(z["n"])]; return {int(i):z["P"][s[j]:s[j+1]] for j,i in enumerate(z["q"])}
def feat():
    import timm; m=timm.create_model("vit_large_patch16_dinov3.lvd1689m",pretrained=True,num_classes=0,img_size=256).to(D).eval(); mu=torch.tensor([.485,.456,.406],device=D).view(1,3,1,1); sd=torch.tensor([.229,.224,.225],device=D).view(1,3,1,1); r=np.random.default_rng(0); I=[];B=[];K=[]
    for i in range(len(C)):
        if C[i]>=0: ys,xs=np.where(M.mask(FS[i],M.grey(FS[i]).shape)); b=np.array([xs.min(),ys.min(),xs.max()+1,ys.max()+1],float); w=np.tile([b[2]-b[0],b[3]-b[1]],2); [(I.append(i),B.append(b+w*(r.normal(0,.08,4) if j else 0)),K.append(0)) for j in range(5)]
    for k in range(5):
        for i,p in pboxes(k).items():
            for b in p[np.argsort(-p[:,4])][:20]: I.append(i); B.append(b[:4]); K.append(1)
    I,B,K=np.array(I),np.array(B),np.array(K); print("crops",len(I),flush=True); G={}
    def crop(i,b,s):
        if i not in G: G[i]=np.asarray(Image.open(FS[i]).convert("RGB")); 
        import cv2; x1,y1,x2,y2=b; z=max(x2-x1,y2-y1,8)*s; c=((x1+x2)/2-z/2,(y1+y2)/2-z/2); q=256/z; return cv2.warpAffine(G[i],np.array([[q,0,-c[0]*q],[0,q,-c[1]*q]],np.float32),(256,256))
    F=[]
    with torch.no_grad(),torch.autocast("cuda",torch.bfloat16):
        for s in range(0,len(I),128):
            o=[]
            for sc in(1.2,2.):
                x=torch.tensor(np.stack([crop(i,b,sc) for i,b in zip(I[s:s+128],B[s:s+128])]),device=D).permute(0,3,1,2).float(); h=0
                for f in(0,1): t=m.forward_features((((x.flip(3) if f else x)/255)-mu)/sd); h=h+torch.cat([t[:,0],t[:,m.num_prefix_tokens:].mean(1)],1)/2
                o.append(h.float())
            F.append(torch.cat(o,1).cpu().numpy())
    np.savez("lesion/typer.npz",I=I,B=B,K=K,F=np.concatenate(F)); print("done",flush=True)
def score():
    from sklearn.linear_model import LogisticRegression as LR; from sklearn.preprocessing import StandardScaler as SS; from sklearn.metrics import roc_auc_score as auc; from joblib import Parallel,delayed; from itertools import combinations
    z=np.load("lesion/typer.npz"); I,K,F=z["I"],z["K"],z["F"]; R=np.concatenate([np.load(f"lesion/mask_{k}.npy") for k in range(5)]); PB={}; [PB.update(pboxes(k)) for k in range(5)]
    q=np.flatnonzero(K==1); key={}
    for n,i in enumerate(I[q]): key.setdefault(int(i),[]).append(n)
    A=np.array([key[int(i)][j] for i in dict.fromkeys(R[:,0]) for j in range(int((R[:,0]==i).sum()))]); Bx=z["B"][q][A]
    for i in list(key)[:40]: assert np.allclose(np.sort(PB[i][:,4])[::-1][:20],R[R[:,0]==i][:,1],atol=1e-6)
    A=A[R[:,2]<2]; Bx=Bx[R[:,2]<2]; R=R[R[:,2]<2]; print("rows",len(R),flush=True)
    FQ=F[q][A]; f_of=FO[R[:,0].astype(int)]; CS=(1e-5,1e-4,1e-3); WS=(0,.25,.5,.75,1)
    def fit(out,c):
        k=(K==0)&~np.isin(FO[I],out); s=SS().fit(F[k]); m=LR(C=c,class_weight="balanced",max_iter=200).fit(s.transform(F[k]),C[I[k]]); u=np.isin(f_of,out); p=np.full(len(R),np.nan); p[u]=m.predict_proba(s.transform(FQ[u]))[:,1]; return (out,c),p
    P=dict(Parallel(20)(delayed(fit)(o,c) for o in [(k,) for k in range(5)]+list(combinations(range(5),2)) for c in CS))
    # one row per box and type
    bid=np.unique(np.c_[R[:,0],np.round(Bx,2)],axis=0,return_inverse=True)[1].ravel(); n=bid.max()+1; sc=np.zeros((n,2)); np.maximum.at(sc,(bid,R[:,2].astype(int)),R[:,1]); one=np.unique(bid,return_index=True)[1]; share=sc[:,1]/sc.sum(1); obj=sc.max(1)
    def rows(p,w): m=(1-w)*share+w*p[one]; b=R[one]; return np.concatenate([np.c_[b[:,0],obj*(1-m),np.zeros(n),b[:,3:]],np.c_[b[:,0],obj*m,np.ones(n),b[:,3:]]])
    def mm(X,folds,col=3): s=np.isin(FO[X[:,0].astype(int)],folds); X=X[s]; a=[np.flatnonzero((C==t)&np.isin(FO,folds)) for t in(0,1)]; return (M.ap(X,0,col,a[0])+M.ap(X,1,col,a[1]))/2
    out=[]; pick=[]; ty=np.zeros(len(R))
    for k in range(5):
        oth=[j for j in range(5) if j!=k]; best=max((mm(rows(np.nansum([np.where(f_of==j,P[tuple(sorted((j,k))),c],0) for j in oth],0),w),oth),-w,c) for c in CS for w in WS); w,c=-best[1],best[2]; pick.append((c,w,round(best[0],3))); p=P[(k,),c]; ty[f_of==k]=p[f_of==k]; X=rows(np.nan_to_num(p),w); out.append(X[FO[X[:,0].astype(int)]==k])
    X=np.concatenate(out); print("picked C, weight, inner score",pick); print("detector's own scores",round(mm(R,range(5)),3)); T_=M.table(X,3); print("with type reader",json.dumps(T_)); print("box",round(mm(X,range(5),4),3))
    h=(R[:,4]>=.5); h=np.flatnonzero(h); h=h[np.argsort(-R[h,1],kind="stable")]; h=h[np.unique(R[h,0],return_index=True)[1]]; y=C[R[h,0].astype(int)]; print("type AUROC on boxed lesions",len(h),"reader",round(auc(y,ty[h]),3),"detector",round(auc(y,share[bid[h]]),3)); json.dump(dict(T_,picked=pick),open("lesion/score_typer.json","w")); np.savez("lesion/fuse.npz",one=R[one],B=Bx[one],obj=obj,share=share,reader=ty[one])
def fuse():
    z=np.load("lesion/fuse.npz"); A=z["one"]; m=np.concatenate([np.load(f"lesion/seg_{k}.npy") for k in range(5)]); b=np.concatenate([np.load(f"lesion/segbox_{k}.npy") for k in range(5)]); u=b[:,2]<2; m,b=m[u],b[u]
    _,one,inv=np.unique(np.c_[b[:,0],np.round(b[:,3:],2)],axis=0,return_index=True,return_inverse=True); inv=inv.ravel(); sc=np.zeros((len(one),2)); np.maximum.at(sc,(inv,b[:,2].astype(int)),b[:,1]); so,ss=sc.max(1),sc[:,1]/sc.sum(1); sb,sm=b[one],m[one]
    def iou(p,Q): a=np.clip(np.minimum(p[2:],Q[:,2:])-np.maximum(p[:2],Q[:,:2]),0,None).prod(1); return a/((p[2:]-p[:2]).prod()+(Q[:,2:]-Q[:,:2]).prod(1)-a)
    def make(w):
        X=[]; used=np.zeros(len(sb),bool); s1=(1-w)*z["share"]+w*z["reader"]
        for j in np.argsort(-z["obj"]):
            q=np.flatnonzero((sb[:,0]==A[j,0])&~used); o,s=z["obj"][j]/2,s1[j]
            if len(q):
                v=iou(z["B"][j],sb[q,3:]); h=q[v.argmax()]
                if v.max()>=.6: used[h]=True; t=o+so[h]/2; s=(o*s+so[h]/2*ss[h])/t; o=t
            X+=[(A[j,0],o*(1-s),0,*A[j,3:]),(A[j,0],o*s,1,*A[j,3:])]
        for h in np.flatnonzero(~used): X+=[(sb[h,0],so[h]/2*(1-ss[h]),0,*sm[h,3:]),(sb[h,0],so[h]/2*ss[h],1,*sm[h,3:])]
        return np.array(X)
    r={n:M.table(make(w),3) for n,w in(("two detectors",0),("two detectors and reader",.5))}; print(json.dumps(r)); json.dump(r,open("lesion/score_fuse.json","w"))
def seg():
    from rfdetr import RFDETRSegSmall
    k=int(a[2]); m=RFDETRSegSmall(pretrain_weights=f"lesion/runs/S{k}/last_ema.pth",num_classes=2); o=[]
    for i in np.where(FO==k)[0]: r=m.predict(Image.open(FS[i]).convert("RGB"),threshold=.001); o+=[(i,r.confidence[j],r.class_id[j],*r.xyxy[j]) for j in np.argsort(-r.confidence)[:20]]
    o=np.array(o); assert np.allclose(np.load(f"lesion/seg_{k}.npy")[:,:2],o[:,:2],atol=1e-3); np.save(f"lesion/segbox_{k}.npy",o)
if __name__=="__main__": {"feat":feat,"score":score,"seg":seg,"fuse":fuse}[a[1]]()
