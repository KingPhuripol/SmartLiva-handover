"""Liver and gallbladder outline, trained only on LUS-7Seg (Mendeley cwc37g672d, CC BY 4.0).
Split by patient 70/10/20. Epoch chosen on the 10%. The 20% and Zenodo 7272660 (another hospital) are scored once."""
import glob,json,os,sys,cv2,numpy as np,torch,torch.nn.functional as F,segmentation_models_pytorch as smp,onnxruntime as ort
from concurrent.futures import ProcessPoolExecutor as P
from PIL import Image
R=os.environ["SMARTLIVA_DATA"]+"/"; D="cuda:0"; S=256
LIV,GB={"肝","肝脏","Live"},{"胆囊","GB"}
def rs(m): return cv2.resize(m,(S,S),interpolation=cv2.INTER_NEAREST)
def lus(f):
    j=json.load(open(f)); im=Image.open(f[:-4]+"jpg").convert("RGB"); m=np.zeros((im.height,im.width),np.uint8)
    for names,v in((LIV,1),(GB,2)):
        for s in j["shapes"]:
            if s["label"] in names: cv2.fillPoly(m,[np.round(np.array(s["points"])).astype(np.int32)],v)
    return np.asarray(im.resize((S,S))),rs(m),f.split("/")[-3],f.split("/")[-2]
def zen(f):
    c,n=f.split("/")[-4],os.path.basename(f)[:-5]; g=glob.glob(f"{R}7272660/{c}/{c}/image/{n}.*"); im=Image.open(g[0]).convert("RGB")
    m=np.zeros((im.height,im.width),np.uint8); cv2.fillPoly(m,[np.round(np.array(json.load(open(f)))).astype(np.int32)],1); return np.asarray(im.resize((S,S))),rs(m),c,n
def load(fn,fs):
    with P(48) as p: r=list(p.map(fn,fs,chunksize=32))
    return np.stack([a[0] for a in r]),np.stack([a[1] for a in r]),np.array([a[2] for a in r]),np.array([a[3] for a in r])
def dice(p,g,k): a,b=(p==k),(g==k); n=a.sum((1,2))+b.sum((1,2)); return np.where(b.sum((1,2))>0,2*(a&b).sum((1,2))/np.maximum(n,1),np.nan)
mu=torch.tensor([.485,.456,.406]).view(1,3,1,1); sd=torch.tensor([.229,.224,.225]).view(1,3,1,1)
class Net(torch.nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,x): return s.m(x).argmax(1).to(torch.uint8)
def aug(x,y):
    n=len(x); a=(torch.rand(n,device=D)-.5)*.7; z=torch.exp((torch.rand(n,2,device=D)-.5)*.9); t=(torch.rand(n,2,device=D)-.5)*.4; fl=(torch.rand(n,device=D)<.5).float()*2-1
    A=torch.zeros(n,2,3,device=D); A[:,0,0]=a.cos()*z[:,0]*fl; A[:,0,1]=-a.sin()*z[:,0]; A[:,1,0]=a.sin()*z[:,1]*fl; A[:,1,1]=a.cos()*z[:,1]; A[:,:,2]=t
    g=F.affine_grid(A,x.shape,align_corners=False); x=F.grid_sample(x,g,align_corners=False); y=F.grid_sample(y[:,None].float(),g,mode="nearest",align_corners=False)[:,0].long()
    r=lambda lo,hi:lo+(hi-lo)*torch.rand(n,1,1,1,device=D); x=(x.clamp(1e-4,1)**r(.5,2)*r(.6,1.4)+r(-.08,.08)); x=x+torch.randn_like(x)*r(0,.06); lo=F.avg_pool2d(x,4); k=(torch.rand(n,1,1,1,device=D)<.25).float()
    return (x*(1-k)+F.interpolate(lo,size=S,mode="bilinear")*k).clamp(0,1),y
if __name__=="__main__":
    X,Y,p,v=load(lus,sorted(glob.glob(R+"LUS-7Seg/*/*/*.json"))); u=np.unique(p); u=np.random.default_rng(2026).permutation(u); a,b=int(.7*len(u)),int(.8*len(u))
    T={"train":np.isin(p,u[:a]),"val":np.isin(p,u[a:b]),"test":np.isin(p,u[b:])}; json.dump({"test_patients":sorted(u[b:].tolist()),"train_patients":sorted(u[:a].tolist())},open("outline_split.json","w"))
    G=lambda A:torch.tensor(A).to(D); xt=G(X[T["train"]]).permute(0,3,1,2); yt=G(Y[T["train"]]).long()
    torch.manual_seed(0); m=smp.Unet("resnet34",encoder_weights="imagenet",classes=3).to(D); E=30; bs=64; o=torch.optim.AdamW(m.parameters(),3e-4,weight_decay=1e-2); st=len(xt)//bs; sc=torch.optim.lr_scheduler.OneCycleLR(o,6e-4,E*st,pct_start=.1); dl=smp.losses.DiceLoss("multiclass"); M,SD=mu.to(D),sd.to(D)
    def pred(q,A):
        q.eval(); 
        with torch.no_grad(): return np.concatenate([q((G(A[i:i+128]).permute(0,3,1,2).float()/255-M)/SD).argmax(1).byte().cpu().numpy() for i in range(0,len(A),128)])
    best=-1
    for e in range(E):
        m.train(); q=torch.randperm(len(xt),device=D)
        for i in range(st):
            k=q[i*bs:(i+1)*bs]; x,y=aug(xt[k].float()/255,yt[k])
            with torch.autocast("cuda",torch.bfloat16): l=m((x-M)/SD); 
            l=l.float(); loss=F.cross_entropy(l,y)+dl(l,y); o.zero_grad(); loss.backward(); o.step(); sc.step()
        w=T["val"]; d=pred(m,X[w]); s=np.nanmean(dice(d,Y[w],1))+.5*np.nanmean(dice(d,Y[w],2))
        if s>best: best=s; torch.save(m.state_dict(),"outline.pt")
        if e%5==4: print(e,round(float(loss),3),round(float(s),4),flush=True)
    m.load_state_dict(torch.load("outline.pt")); m=m.cpu().eval(); torch.onnx.export(Net(m),torch.rand(1,3,S,S),"liver_outline.onnx",input_names=["image"],output_names=["mask"],opset_version=17,dynamo=False)
    import onnx; from onnxruntime.transformers.float16 import convert_float_to_float16 as c16; onnx.save(c16(onnx.load("liver_outline.onnx"),keep_io_types=True),"liver_outline.onnx")
    Zx,Zy,Zc,_=load(zen,sorted(glob.glob(R+"7272660/*/*/segmentation/liver/*.json")))
    from concurrent.futures import ThreadPoolExecutor as TP
    def onx(f,A):
        so=ort.SessionOptions(); so.intra_op_num_threads=2; s=ort.InferenceSession(f,so,providers=["CPUExecutionProvider"]); N=lambda x:((x.astype(np.float32)/255-mu.numpy()[0,:,0,0])/sd.numpy()[0,:,0,0]).transpose(2,0,1)[None]
        with TP(32) as t: return np.concatenate(list(t.map(lambda x:s.run(None,{"image":N(x)})[0],A)))
    def ci(d,g):
        r=np.random.default_rng(0); U=np.unique(g); ix={k:np.where(g==k)[0] for k in U}; o=[np.nanmean(d[np.concatenate([ix[k] for k in r.choice(U,len(U))])]) for _ in range(500)]; return [round(float(z),3) for z in(np.nanmean(d),*np.percentile(o,[2.5,97.5]))]
    w=T["test"]; d=onx("liver_outline.onnx",X[w]); z=onx("liver_outline.onnx",Zx); I=np.arange(len(Zx)); L=dice(d,Y[w],1)
    out=dict(train="LUS-7Seg, 70% of patients",images={k:int(t.sum()) for k,t in T.items()},patients={k:int(len(np.unique(p[t]))) for k,t in T.items()},test_liver_dice=ci(L,p[w]),test_gallbladder_dice=ci(dice(d,Y[w],2),p[w]),by_view={k:round(float(np.nanmean(L[v[w]==k])),3) for k in np.unique(v)},zenodo_images=len(Zx),zenodo_liver_dice=ci(dice(z,Zy,1),I),zenodo_by_class={k:round(float(np.nanmean(dice(z,Zy,1)[Zc==k])),3) for k in np.unique(Zc)})
    json.dump(out,open("outline.json","w"),indent=1); print(json.dumps(out,indent=1))
