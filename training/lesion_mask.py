"""3.8.0: an outline inside each lesion box. U-Net (ResNet-34) on a crop around the box; the detector does not change.
  python lesion_mask.py boxes K     out-of-fold boxes of the shipped recipe (fold K)
  python lesion_mask.py train K     K = 0-4: without that fold, then outlines for its boxes. K = all: every image, for the app
  python lesion_mask.py score [mask|seg]   seg = RF-DETR-Seg-S, tried and not used
  python lesion_mask.py export"""
import glob,json,os,sys,cv2,numpy as np,torch,torch.nn.functional as F; from PIL import Image
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"../backend")); from src.models.segmentation.lesion_outline import SIZE as S,crop,model_input as inputs,to_image as back,window
O="lesion/"; IX=json.load(open(O+"index.json")); C,FO=np.array(IX["cls"]),np.array(IX["fold"]); FS=IX["files"]; D="cuda"
def poly(f):
    d,c=f.rsplit("/image/",1)[0],os.path.basename(f).rsplit(".",1)[0]; m=json.load(open(f"{d}/segmentation/mass/{c}.json")); return [np.array(p,np.float32) for p in (m if np.ndim(m[0][0])>0 else [m])]
def grey(f): return cv2.cvtColor(np.asarray(Image.open(f).convert("RGB")),cv2.COLOR_RGB2GRAY)
def mask(f,shape): m=np.zeros(shape,np.uint8); cv2.fillPoly(m,[p.round().astype(int) for p in poly(f)],1); return m
def net(): import segmentation_models_pytorch as smp; return smp.Unet("resnet34",encoder_weights="imagenet",in_channels=3,classes=1)
def boxes(k):
    from rfdetr import RFDETRSmall; q=np.where(FO==k)[0]; m=RFDETRSmall(pretrain_weights=O+f"runs/B{k}/last_ema.pth",num_classes=2); P=[]
    for i in range(0,len(q),32): P+=[np.c_[r.xyxy,r.confidence,r.class_id] for r in m.predict([Image.open(FS[j]).convert("RGB") for j in q[i:i+32]],threshold=.001)]
    np.savez(O+f"box_{k}.npz",q=q,n=[len(p) for p in P],P=np.concatenate(P))
def train(k):
    torch.manual_seed(0); r=np.random.default_rng(0); tr=[i for i in np.where((C>=0)&(FO!=(-1 if k=="all" else int(k))))[0]]; G=[grey(FS[i]) for i in tr]; M=[mask(FS[i],g.shape) for i,g in zip(tr,G)]; B=[]
    for m in M: ys,xs=np.where(m); B.append((xs.min(),ys.min(),xs.max()+1,ys.max()+1))
    m=net().to(D); E=60; bs=32; st=len(tr)//bs; o=torch.optim.AdamW(m.parameters(),5e-4,weight_decay=.02); sc=torch.optim.lr_scheduler.OneCycleLR(o,5e-4,E*st,pct_start=.1)
    def one(j):
        b=np.array(B[j],float); s=np.r_[b[2:]-b[:2],b[2:]-b[:2]]; b=b+r.uniform(-.17,.17,4)*s; g,t=G[j],M[j]; x,y=inputs(g,b),crop(t,window(b),cv2.INTER_NEAREST)
        if r.random()<.5: x,y=x[:,:,::-1],y[:,::-1]
        A=cv2.getRotationMatrix2D((S/2,S/2),r.uniform(-20,20),r.uniform(.85,1.15)); x=np.stack([cv2.warpAffine(c.copy(),A,(S,S)) for c in x]).astype(np.float32)/255; y=cv2.warpAffine(y.copy(),A,(S,S),flags=cv2.INTER_NEAREST)
        x[:2]=np.clip(x[:2]**r.uniform(.6,1.6)*r.uniform(.7,1.3)+r.normal(0,r.uniform(0,.05),(S,S)),0,1); 
        if r.random()<.3: x[0]=x[1]=cv2.GaussianBlur(x[0],(0,0),r.uniform(.5,2))
        return x,y
    for e in range(E):
        m.train(); p=r.permutation(len(tr))
        for i in range(st):
            z=[one(j) for j in p[i*bs:(i+1)*bs]]; x=torch.tensor(np.stack([a for a,_ in z]),dtype=torch.float32,device=D); y=torch.tensor(np.stack([b for _,b in z]),device=D).float()[:,None]
            with torch.autocast("cuda",torch.bfloat16): l=m(x-.5)
            l=l.float(); q=l.sigmoid(); loss=F.binary_cross_entropy_with_logits(l,y)+1-((2*(q*y).sum((1,2,3))+1)/(q.sum((1,2,3))+y.sum((1,2,3))+1)).mean(); o.zero_grad(); loss.backward(); o.step(); sc.step()
    m.eval(); torch.save(m.state_dict(),O+f"mask_{k}.pt"); print(k,"loss",round(float(loss),3),flush=True)
    if k!="all": outlines(m,k)
def outlines(m,k):
    z=np.load(O+f"box_{k}.npz"); e=np.r_[0,np.cumsum(z["n"])]; out=[]
    for a,i in enumerate(z["q"]):
        P=z["P"][e[a]:e[a+1]]; P=P[np.argsort(-P[:,4])][:20]; g=grey(FS[i]); t=mask(FS[i],g.shape).astype(bool) if C[i]>=0 else None
        with torch.no_grad(): Q=m(torch.tensor(np.stack([inputs(g,p[:4]) for p in P]),device=D).float()/255-.5).sigmoid()[:,0].float().cpu().numpy()
        for p,q in zip(P,Q):
            u=back(q,p[:4],g.shape); iou=0. if t is None else float((u&t).sum()/max((u|t).sum(),1)); bi=0.
            if t is not None: ys,xs=np.where(t); w=[xs.min(),ys.min(),xs.max()+1,ys.max()+1]; ix=max(0,min(w[2],p[2])-max(w[0],p[0]))*max(0,min(w[3],p[3])-max(w[1],p[1])); bi=ix/((w[2]-w[0])*(w[3]-w[1])+(p[2]-p[0])*(p[3]-p[1])-ix)
            out.append((i,p[4],p[5],iou,bi))
    np.save(O+f"mask_{k}.npy",np.array(out))
def ap(R,cls,col,pos,cut=.5):
    """AP over 101 recall points; at most one lesion per image in this set. cls None ignores the type."""
    R=R if cls is None else R[R[:,2]==cls]; R=R[np.argsort(-R[:,1],kind="stable")]; hit=(R[:,col]>=cut)&np.isin(R[:,0],pos); first=np.zeros(len(R),bool); k=np.flatnonzero(hit); first[k[np.unique(R[k,0],return_index=True)[1]]]=True
    rc=np.cumsum(first)/len(pos); pr=np.cumsum(first)/np.arange(1,len(R)+1); pr=np.maximum.accumulate(pr[::-1])[::-1]; return float(np.interp(np.linspace(0,1,101),rc,pr,right=0).mean())
def table(R,c):
    """Estimate and 95% interval, look-alike images resampled together."""
    f=lambda R,T:(lambda b,m:np.array([(b+m)/2,b,m,ap(R,None,c,np.flatnonzero(T>=0))]))(ap(R,0,c,np.flatnonzero(T==0)),ap(R,1,c,np.flatnonzero(T==1)))
    r=np.random.default_rng(0); g=np.array(IX["group"]); U=[np.flatnonzero(g==u) for u in np.unique(g)]; rows=[R[R[:,0]==i] for i in range(len(C))]; B=[]
    for _ in range(300):
        k=np.concatenate([U[j] for j in r.integers(len(U),size=len(U))]); q=[rows[i].copy() for i in k]
        for n,a in enumerate(q): a[:,0]=n
        B.append(f(np.concatenate(q),C[k]))
    return {n:[round(float(v),3) for v in z] for n,z in zip(("mean_of_types","benign","malignant","ignoring_type"),np.c_[f(R,C),np.percentile(B,[2.5,97.5],0).T])}
def score(arm="mask"):
    R=np.concatenate([np.load(O+f"{arm}_{k}.npy") for k in range(5)]); o=dict(outline=table(R,3),box=table(R,4)); L=R[np.isin(R[:,0],np.flatnonzero(C>=0))]; o["outline_ignoring_type_lesion_images_only"]=round(ap(L,None,3,np.flatnonzero(C>=0)),3); o["outline_mean_of_types_lesion_images_only"]=round((ap(L,0,3,np.flatnonzero(C==0))+ap(L,1,3,np.flatnonzero(C==1)))/2,3)
    hit=R[R[:,4]>=.5]; hit=hit[np.argsort(-hit[:,1],kind="stable")]; v=hit[np.unique(hit[:,0],return_index=True)[1],3]; d=2*v/(1+v); o["correctly_boxed"]=dict(lesions=len(v),median_dice=round(float(np.median(d)),3),mean_dice=round(float(d.mean()),3),share_iou_at_least_half=round(float((v>=.5).mean()),3)); json.dump(o,open(O+f"score_{arm}.json","w"),indent=1); print(arm,json.dumps(o))
def export():
    m=net(); m.load_state_dict(torch.load(O+"mask_all.pt",map_location="cpu")); torch.onnx.export(torch.nn.Sequential(m,torch.nn.Sigmoid()).eval(),torch.rand(1,3,S,S),"lesion_outline.onnx",input_names=["image"],output_names=["mask"],opset_version=17,dynamo=False)
    import onnx; from onnxruntime.transformers.float16 import convert_float_to_float16 as c16; onnx.save(c16(onnx.load("lesion_outline.onnx"),keep_io_types=True),"lesion_outline.onnx")
if __name__=="__main__":
    a=sys.argv; {"boxes":lambda:boxes(int(a[2])),"train":lambda:train(a[2]),"score":lambda:score(*a[2:]),"export":export}[a[1]]()
