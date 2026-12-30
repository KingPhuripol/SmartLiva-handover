"""Which of the seven standard liver views an image shows (3.7.0). LUS-7Seg (CC BY 4.0), split by person from outline.py.
Everything outside the ultrasound fan is blacked out, because many images carry an icon of the probe position, which would give the view away.
  python view.py data
  python view.py train 0    (used; 1 and 2 show the spread)
  python view.py export"""
import os,sys; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"../backend"))
from outline import *; import timm
from src.models.view import clean
def one(f): return clean(Image.open(f).convert("RGB")),f.split("/")[-3],f.split("/")[-2],bool((lambda a:((a.max(2).astype(int)-a.min(2))>60).mean()>.004)(np.asarray(Image.open(f).convert("RGB").resize((S,S)))))
def data():
    with P(64) as p: r=list(p.map(one,[f[:-4]+"jpg" for f in sorted(glob.glob(R+"LUS-7Seg/*/*/*.json"))],chunksize=16))
    np.savez("view.npz",X=np.stack([a[0] for a in r]),p=np.array([a[1] for a in r]),v=np.array([a[2] for a in r]),colour=np.array([a[3] for a in r])); print(len(r),"colour",sum(a[3] for a in r))
def aug_(x):
    n=len(x); u=lambda a,b:a+(b-a)*torch.rand(n,1,1,1,device=D); a=(torch.rand(n,device=D)-.5)*.35; z=1+(torch.rand(n,2,device=D)-.5)*.35; A=torch.zeros(n,2,3,device=D); A[:,0,0]=a.cos()*z[:,0]; A[:,0,1]=-a.sin()*z[:,0]; A[:,1,0]=a.sin()*z[:,1]; A[:,1,1]=a.cos()*z[:,1]; A[:,:,2]=(torch.rand(n,2,device=D)-.5)*.2
    x=F.grid_sample(x,F.affine_grid(A,x.shape,align_corners=False),align_corners=False); w=(x>.02).float(); x=(x.clamp(1e-4,1)**u(.6,1.7)*u(.6,1.4)+torch.randn_like(x)*u(0,.05))*w; lo=F.avg_pool2d(x,3,1,1); return torch.where(u(0,1)<.3,lo,x).clamp(0,1)
def ci(f,g,n=1000): r=np.random.default_rng(0); _,i=np.unique(g,return_inverse=True); ix=np.split(np.argsort(i,kind="stable"),np.cumsum(np.bincount(i))[:-1]); return [round(float(z),3) for z in(f(np.arange(len(g))),*np.percentile([f(np.concatenate([ix[k] for k in r.integers(len(ix),size=len(ix))])) for _ in range(n)],[2.5,97.5]))]
def train(seed):
    Z=np.load("view.npz"); sp=json.load(open("outline_split.json")); p=Z["p"]; tr,te=np.isin(p,sp["train_patients"]),np.isin(p,sp["test_patients"]); va=~tr&~te; C=sorted(set(Z["v"].tolist())); y=np.array([C.index(a) for a in Z["v"]]); G=lambda a:torch.tensor(a).to(D); X=G(Z["X"])[:,None]; Yt=G(y); it=G(np.flatnonzero(tr)); N=lambda x:((x.repeat(1,3,1,1)-mu.to(D))/sd.to(D))
    torch.manual_seed(seed); m=timm.create_model("resnet34",pretrained=True,num_classes=7).to(D); E=14; bs=64; o=torch.optim.AdamW(m.parameters(),4e-4,weight_decay=.05); st=len(it)//bs; sc=torch.optim.lr_scheduler.OneCycleLR(o,4e-4,E*st,pct_start=.15)
    for e in range(E):
        m.train(); q=it[torch.randperm(len(it),device=D)]
        for i in range(st):
            k=q[i*bs:(i+1)*bs]
            with torch.autocast("cuda",torch.bfloat16): l=m(N(aug_(X[k].float()/255)))
            loss=F.cross_entropy(l.float(),Yt[k],label_smoothing=.1); o.zero_grad(); loss.backward(); o.step(); sc.step()
    m.eval(); torch.save(m.state_dict(),f"view_{seed}.pt")
    with torch.no_grad(): Q=torch.cat([m(N(X[i:i+256].float()/255)).softmax(1) for i in range(0,len(X),256)]).cpu().numpy()
    s,a=Q.max(1),Q.argmax(1); ok=a==y; o_=np.argsort(-s[va]); run=np.cumsum(ok[va][o_])/np.arange(1,va.sum()+1); cut=float(s[va][o_][np.flatnonzero(run>=.95).max()])
    def f1(i): c=np.zeros((7,7)); np.add.at(c,(y[te][i],a[te][i]),1); return np.mean(2*np.diag(c)/np.maximum(c.sum(0)+c.sum(1),1))
    c=np.zeros((7,7),int); np.add.at(c,(y[te],a[te]),1); T,g=ok[te],p[te]; sure=s[te]>=cut; col=Z["colour"][te]
    r=dict(classes=C,cutoff=round(cut,4),people={"train":len(set(p[tr])),"validation":len(set(p[va])),"test":len(set(g))},test_images=int(te.sum()),accuracy=ci(lambda i:T[i].mean(),g),macro_f1=ci(f1,g),found={k:round(c[j,j]/c[j].sum(),3) for j,k in enumerate(C)},right_when_named={k:round(c[j,j]/c[:,j].sum(),3) for j,k in enumerate(C)},not_sure=round(float((~sure).mean()),3),accuracy_when_sure=ci(lambda i:T[i][sure[i]].mean(),g),accuracy_images_with_colour=[round(float(T[col].mean()),3),int(col.sum())],accuracy_images_without_colour=[round(float(T[~col].mean()),3),int((~col).sum())],confusion_rows_true=c.tolist())
    json.dump(r,open(f"view_{seed}.json","w"),indent=1); print(seed,{k:v for k,v in r.items() if k!="confusion_rows_true"},c.tolist(),flush=True)
def export():
    m=timm.create_model("resnet34",num_classes=7); m.load_state_dict(torch.load("view_0.pt",map_location="cpu")); torch.onnx.export(torch.nn.Sequential(m,torch.nn.Softmax(1)).eval(),torch.rand(1,3,S,S),"view.onnx",input_names=["image"],output_names=["probs"],opset_version=17,dynamo=False)
    import onnx; from onnxruntime.transformers.float16 import convert_float_to_float16 as c16; onnx.save(c16(onnx.load("view.onnx"),keep_io_types=True),"view.onnx")
if __name__=="__main__":
    a=sys.argv; {"data":data,"train":lambda:train(int(a[2])),"export":export}[a[1]]()
