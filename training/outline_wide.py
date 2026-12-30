"""Liver outline for other scanners. Starts from outline.py (run that first: it makes outline_split.json) and adds
  s  training images redrawn as the wide wedge of a phased-array probe, with a different gain and speckle
  z  the liver outlines of Zenodo 7272660
  u  public liver images without an outline, labelled by the three "sz" models; pixels under 0.8 confidence are ignored
Stages, in order:
  python outline_wide.py data
  python outline_wide.py train sz 0    (also 1 and 2)
  python outline_wide.py label
  python outline_wide.py train szu 1   (0 and 2 only to see how much a new seed changes)
  python outline_wide.py score [final] (the last 12 Polish frames are shown only with "final")
  python outline_wide.py export        (liver_outline.onnx from szu, seed 1)
To score Zenodo as an unseen hospital, train "s" and leave z out."""
import sys
from outline import *; from outline_refs import *; from scipy.io import loadmat
def fan(g):
    m=cv2.morphologyEx((g>10).astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); k,l,s,_=cv2.connectedComponentsWithStats(m,8)
    return m*0+1 if k<2 else cv2.morphologyEx((l==1+s[1:,4].argmax()).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((25,25),np.uint8))
def app(a,poly=None):
    a=np.asarray(a); a=np.repeat(a[...,None],3,2) if a.ndim==2 else a[...,:3]; a=a.copy(); a[:int(len(a)*.12)]=0; f=fan(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)); x=np.asarray(Image.fromarray(a).resize((S,S))); m=None
    if poly: m=np.zeros(a.shape[:2],np.uint8); cv2.fillPoly(m,[np.round(np.array(poly)/100*[a.shape[1],a.shape[0]]).astype(np.int32)],1); m[:int(len(a)*.12)]=0; m=rs(m*f)
    return x,rs(f),m
def data():
    X,Y,p,v=load(lus,sorted(glob.glob(R+"LUS-7Seg/*/*/*.json"))); Zx,Zy,Zc,_=load(zen,sorted(glob.glob(R+"7272660/*/*/segmentation/liver/*.json")))
    M=loadmat(R+"Fatty/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat")["data"][0]; P_=[app(M[i]["images"][0],POL[i]) for i in sorted(POL)]
    still={int(os.path.basename(f).split("_")[0].split("-")[1]):f for f in sorted(glob.glob(R+"TCIA-liver/still/*"),reverse=True)}  # first still of each patient
    U=[app(Image.open(still[i]).convert("RGB"),USA[i]) for i in USA]
    f=json.load(open("usliver_new.json"))
    un=[("pol",M[i]["images"][0]) for i in range(55) if i not in POL]+[("tcia",still[i]) for i in still if i not in USA]+[("usl",a) for a in f]+[("foc",a) for a in sorted(glob.glob(R+"FOCUS-7D/private_challenge/classification/Liver/**/*.*",recursive=True)) if a.lower().endswith((".png",".jpg"))]
    print({k:sum(a==k for a,_ in un) for k in("pol","tcia","usl","foc")})
    with P(40) as t: Q=list(t.map(app,[np.asarray(a) if not isinstance(a,str) else np.asarray(Image.open(a).convert("RGB")) for _,a in un],chunksize=8))
    np.savez("wide.npz",X=X,Y=Y,p=p,v=v,Zx=Zx,Zy=Zy,Zc=Zc,Px=np.stack([a[0] for a in P_]),Pf=np.stack([a[1] for a in P_]),Py=np.stack([a[2] for a in P_]),Ux=np.stack([a[0] for a in U]),Uf=np.stack([a[1] for a in U]),Uy=np.stack([a[2] for a in U]),Qx=np.stack([a[0] for a in Q]),Qf=np.stack([a[1] for a in Q]),Qn=np.array([k for k,_ in un]))
def train(rec,seed):
    Z=dict(np.load("wide.npz")); sp=json.load(open("outline_split.json")); tr=np.isin(Z["p"],sp["train_patients"]); te=np.isin(Z["p"],sp["test_patients"])
    G=lambda A:torch.tensor(A).to(D); xt,yt=[Z["X"][tr]],[Z["Y"][tr]]
    if "z" in rec: xt+=[Z["Zx"]]*2; yt+=[Z["Zy"]]*2
    if "u" in rec: q=np.load("self_labels.npz"); k=q["keep"]; n=max(1,round(2500/k.sum())); xt+=[Z["Qx"][k]]*n; yt+=[q["y"][k]]*n
    xt=G(np.concatenate(xt)).permute(0,3,1,2); yt=G(np.concatenate(yt)).long(); print(rec,len(xt),flush=True)
    torch.manual_seed(seed); m=smp.Unet("resnet34",encoder_weights="imagenet",classes=3).to(D); E=30; bs=64; lr=6e-4; o=torch.optim.AdamW(m.parameters(),lr,weight_decay=1e-2); st=len(xt)//bs; sc=torch.optim.lr_scheduler.OneCycleLR(o,lr,E*st,pct_start=.1); dl=smp.losses.DiceLoss("multiclass",ignore_index=255); M,SD=mu.to(D),sd.to(D)
    yy,xx=torch.meshgrid(torch.linspace(-1,1,S,device=D),torch.linspace(-1,1,S,device=D),indexing="ij")
    def sector(x,y):
        """Resample a curved-probe image into the wide wedge of a phased-array probe: polar grid about an apex near the top edge."""
        n=len(x); u=lambda a,b:a+(b-a)*torch.rand(n,1,1,device=D); ax,ay=u(-.15,.15),u(-1.05,-.85); r=torch.hypot(xx-ax,yy-ay); t=torch.atan2(xx-ax,yy-ay); h=u(.6,1.0); R=u(1.5,1.9); ins=(t.abs()<h)&(r<R)
        ts=t/h*u(.45,.75)*torch.where(torch.rand(n,1,1,device=D)<.5,1.,-1.); sy=u(-1.9,-1.4); rs_=u(.35,.8)+r/R*u(1.4,2.1); g=torch.stack([u(-.2,.2)+rs_*ts.sin(),sy+rs_*ts.cos()],-1)
        a=F.grid_sample(x,g,align_corners=False)*ins[:,None]; b=F.grid_sample(y[:,None].float(),g,mode="nearest",align_corners=False)[:,0].long()*ins; return a,b,ins[:,None]
    def look(x,ins):
        n=len(x); r=lambda lo,hi:lo+(hi-lo)*torch.rand(n,1,1,1,device=D); w=ins.float(); mean=(x*w).sum((1,2,3),keepdim=True)/(3*w.sum((1,2,3),keepdim=True)+1); c=r(.35,1.1); x=(mean+c*(x-mean))
        q=torch.randn(n,1,S,S,device=D); q=F.avg_pool2d(q,(1,5),1,(0,2))*2; x=x*(1+q*r(0,.35)); s=torch.linspace(-1,1,S,device=D).view(1,1,1,S); d=torch.linspace(-1,1,S,device=D).view(1,1,S,1); x=x*(1+s*r(-.45,.45))*(1+d*r(-.4,.4)); return (x*w+r(-.05,.15)*w).clamp(0,1)
    def pred(q,A,prob=False):
        q.eval()
        with torch.no_grad(): return np.concatenate([(lambda l:(l.softmax(1).max(1)[0].half() if prob else l.argmax(1).byte()).cpu().numpy())(q((G(A[i:i+128]).permute(0,3,1,2).float()/255-M)/SD).float()) for i in range(0,len(A),128)])
    for e in range(E):
        m.train(); q=torch.randperm(len(xt),device=D)
        for i in range(st):
            k=q[i*bs:(i+1)*bs]; x,y=xt[k].float()/255,yt[k]
            if "s" in rec:
                f=torch.rand(len(x),device=D)<.4; a,b,ins=sector(x[f],y[f]); j=torch.rand(len(x),device=D)<.6; full=torch.ones_like(x[:,:1],dtype=torch.bool); x=x.clone(); y=y.clone(); x[f]=a; y[f]=b; full[f]=ins; z=look(x,full&(x.sum(1,keepdim=True)>.03)); x=torch.where(j[:,None,None,None],z,x)
                t=torch.rand(len(x),device=D)<.4; h=int(S*.12); x[t,:,:h]=0; y[t,:h]=0
            x,y=aug(x,y)
            with torch.autocast("cuda",torch.bfloat16): l=m((x-M)/SD)
            l=l.float(); loss=F.cross_entropy(l,y,ignore_index=255)+dl(l,y); o.zero_grad(); loss.backward(); o.step(); sc.step()
    P_={k:pred(m,Z[k]) for k in("Px","Ux","Zx","Qx")}; P_["Lx"]=pred(m,Z["X"][te]); P_["Qc"]=pred(m,Z["Qx"],True); np.savez(f"wide_{rec}_{seed}.npz",**P_); torch.save(m.state_dict(),f"wide_{rec}_{seed}.pt");
def label():
    Z=np.load("wide.npz"); F=[dict(np.load(f)) for f in sorted(glob.glob("wide_sz_[0-2].npz"))]; print(len(F),"seeds")
    y=F[0]["Qx"].copy(); f=Z["Qf"]>0; agree=np.all([q["Qx"]==y for q in F],0); c=np.mean([q["Qc"].astype(np.float32) for q in F],0); bad=(~agree)|(c<.8); y[~f]=0; w=y.copy(); w[bad&f]=255
    fr=f.sum((1,2)); liv=((w==1)&f).sum((1,2))/fr; dou=(bad&f).sum((1,2))/fr; keep=(liv>.12)&(dou<.35); n=Z["Qn"]; print({k:(int(keep[n==k].sum()),int((n==k).sum()),round(float(np.median(liv[n==k])),2)) for k in np.unique(n)}); np.savez("self_labels.npz",y=w,keep=keep)
def score():
    Z=dict(np.load("wide.npz")); te=np.isin(Z["p"],json.load(open("outline_split.json"))["test_patients"]); d=lambda p,g:(2*(p&g).sum((1,2))/np.maximum(p.sum((1,2))+g.sum((1,2)),1))
    def row(n,q):
        a=lambda k,f,k2="":(q[k]==1)&(Z[f]>0); P=d(a("Px","Pf"),Z["Py"]>0); Y=Z["Y"][te]; L=[Y==1,Y==2]; g=L[1].any((1,2)); c=(a("Px","Pf")&(Z["Py"]>0)).sum((1,2))/(Z["Py"]>0).sum((1,2))
        print(f"{n:22s} Poland first12 {P[:12].mean():.3f} covered {c[:12].mean():.2f}"+(f" LAST12 {P[12:].mean():.3f} covered {c[12:].mean():.2f}" if "final" in sys.argv else "")+f" | USA {d(a('Ux','Uf'),Z['Uy']>0).mean():.3f} | Zenodo {d(q['Zx']==1,Z['Zy']==1).mean():.3f} | LUS {d(q['Lx']==1,L[0])[L[0].any((1,2))].mean():.3f} gb {d((q['Lx']==2)[g],L[1][g]).mean():.3f}",flush=True)
    for f in sorted(glob.glob("wide_*_?.npz")): row(f[5:-4],dict(np.load(f)))
def export():
    m=smp.Unet("resnet34",encoder_weights=None,classes=3); m.load_state_dict(torch.load("wide_szu_1.pt",map_location="cpu")); torch.onnx.export(Net(m.eval()),torch.rand(1,3,S,S),"liver_outline.onnx",input_names=["image"],output_names=["mask"],opset_version=17,dynamo=False)
    import onnx; from onnxruntime.transformers.float16 import convert_float_to_float16 as c16; onnx.save(c16(onnx.load("liver_outline.onnx"),keep_io_types=True),"liver_outline.onnx")
if __name__=="__main__":
    a=sys.argv
    if a[1]=="train": train(a[2],int(a[3]))
    else: {"data":data,"label":label,"score":score,"export":export}[a[1]]()
