"""Pick and test the 3.1.0 lesion model.
  lesion_test.py tcia         TCIA stills (DICOM) to PNG without coloured contrast or Doppler screens. Needs pydicom. We then looked at all 468: none was a contrast screen.
  lesion_test.py score A      score three seeds of a recipe on every set, A to D
  lesion_test.py pick         choose on DEV, export, and compare with the 3.0.0 file (lesion/onnx/lesion_int8.onnx)
DEV: SMC-LUD (lesions, Korea) and Byra (55 people, Poland). It picks the recipe and seed, and sets the cut-off: 80% of Byra images stay clear.
TEST: BEHSOF (Iran, people scanned for fatty liver) and TCIA (USA, mostly HCC). Nobody checked Byra or BEHSOF for lesions, so a flag there is only presumed false.
All results were printed together, so TEST was not blinded. Run `pick` with the ONNX Runtime version in requirements.txt: 8-bit scores depend on it."""
import glob,json,os,shutil,sys,cv2,numpy as np
from concurrent.futures import ProcessPoolExecutor as PP,ThreadPoolExecutor as TP
from PIL import Image
R=os.environ["SMARTLIVA_DATA"]+"/"; O="lesion/"; SEEDS=(0,1,2)
def dcm(f):
    import pydicom
    d=pydicom.dcmread(f); a=d.pixel_array
    if a.ndim==4: return "clip"
    a=np.dstack([a]*3) if a.ndim==2 else pydicom.pixels.convert_color_space(a,d.PhotometricInterpretation,"RGB") if "YBR" in d.PhotometricInterpretation else a
    a=a[int(.1*a.shape[0]):]; h=cv2.cvtColor(a,cv2.COLOR_RGB2HSV)
    if ((h[...,1]>70)&(h[...,2]>40)).mean()>.012: return "contrast or Doppler"
    cv2.imwrite(R+"TCIA-liver/png/"+os.path.basename(f)[:-4]+".png",a[...,::-1]); return "B-mode"
if sys.argv[1]=="tcia":
    import collections; shutil.rmtree(R+"TCIA-liver/png",ignore_errors=True); os.makedirs(R+"TCIA-liver/png")
    with PP(48) as p: print(collections.Counter(p.map(dcm,sorted(glob.glob(R+"TCIA-liver/still/*.dcm"))))); sys.exit()
from sklearn.metrics import roc_auc_score
r=np.random.default_rng(0); S=[(f,c,c+f.split("/")[-2]) for c,d in(("HCC","HCC/HCC_clean*"),("Hem","Hemangioma/Hem_clean*")) for f in sorted(glob.glob(R+f"SMC-LUD/extracted/original_data/{d}/*/*.*"))]; S=[S[i] for i in np.sort(r.choice(len(S),1200,replace=False))]
r=np.random.default_rng(0); L=[str(r.choice(sorted(glob.glob(R+f"LUS-7Seg/{p}/*/*.jpg")))) for p in sorted(json.load(open("outline_split.json"))["test_patients"])]
SET=dict(byra=[f for p in sorted(glob.glob(R+"Fatty/extracted/by_patient/*")) for f in sorted(glob.glob(p+"/*.png"))[::4]],smc=[f for f,_,_ in S],behsof=[str(x) for x in np.random.default_rng(1).choice(sorted(glob.glob(R+"Iran-BEHSOF/extracted/BEHSOF/*/*.jpg")),600,replace=False)],tcia=sorted(glob.glob(R+"TCIA-liver/png/*.png")),lus=L)
hcc=np.array([c=="HCC" for _,c,_ in S]); G=dict(byra=np.array([f.split("/")[-2] for f in SET["byra"]]),smc=np.array([g for _,_,g in S]),tcia=np.array([os.path.basename(f).split("_")[0] for f in SET["tcia"]]),behsof=np.arange(600),lus=np.arange(len(L)))
top=lambda a:a[:,:2].max(1); sep=lambda n,p:float(roc_auc_score(np.r_[np.zeros(len(n)),np.ones(len(p))],np.r_[top(n),top(p)])); mal=lambda a:a[:,1]/(a[:,0]+a[:,1]+1e-9)
def ci(v,g,n=1000):
    r=np.random.default_rng(0); _,i=np.unique(g,return_inverse=True); a,c=np.bincount(i,v),np.bincount(i); k=r.integers(len(c),size=(n,len(c))); return [round(float(z),3) for z in(np.mean(v),*np.percentile(a[k].sum(1)/c[k].sum(1),[2.5,97.5]))]
run=lambda a,s:O+f"runs/{a}all"+(f"_s{s}" if s else "")
def rates(x,t):
    f={k:top(v)>=t for k,v in x.items()}; pt=np.array([f["tcia"][G["tcia"]==p].any() for p in np.unique(G["tcia"])])
    return dict(poland_not_flagged=ci(~f["byra"],G["byra"]),iran_not_flagged=ci(~f["behsof"],G["behsof"]),korea_HCC_flagged=ci(f["smc"][hcc],G["smc"][hcc]),korea_hemangioma_flagged=ci(f["smc"][~hcc],G["smc"][~hcc]),usa_images_flagged=ci(f["tcia"],G["tcia"]),usa_people_flagged=ci(pt,np.arange(len(pt))),china_healthy_not_flagged=ci(~f["lus"],G["lus"]))
if sys.argv[1]=="score":
    from rfdetr import RFDETRSmall
    with TP(48) as t: I={k:list(t.map(lambda f:Image.open(f).convert("RGB"),v)) for k,v in SET.items()}
    for s in SEEDS:
        m=RFDETRSmall(pretrain_weights=run(sys.argv[2],s)+"/last_ema.pth",num_classes=2)
        np.savez(run(sys.argv[2],s)+".npz",**{k:np.array([[p.confidence[p.class_id==c].max() if (p.class_id==c).any() else 0 for c in(0,1)] for i in range(0,len(v),64) for p in m.predict(v[i:i+64],threshold=.001)]) for k,v in I.items()})
    sys.exit()
import onnxruntime as ort
X={(a,s):dict(np.load(run(a,s)+".npz")) for a in "ABCD" for s in SEEDS}; REC={}
for a in "ABCD":
    q=[X[a,s] for s in SEEDS]; w=[rates(x,np.quantile(top(x["byra"]),.8)) for x in q]
    REC[a]=dict(dev_auroc_korea_vs_poland=[round(sep(x["byra"],x["smc"]),3) for x in q],test_auroc_usa_vs_iran=[round(sep(x["behsof"],x["tcia"]),3) for x in q],at_80pct_poland_not_flagged={k:[z[k][0] for z in w] for k in w[0]})
best=max("ABCD",key=lambda a:np.mean(REC[a]["dev_auroc_korea_vs_poland"])); seed=int(np.argmax(REC[best]["dev_auroc_korea_vs_poland"])); print("picked",best,"seed",seed)
D=O+f"onnx31/{best}{seed}/"; N=D+"lesion_int8.onnx"
if not os.path.exists(N):
    from rfdetr import RFDETRSmall; from onnxruntime.quantization import quantize_dynamic,QuantType
    os.makedirs(D,exist_ok=True); RFDETRSmall(pretrain_weights=run(best,seed)+"/last_ema.pth",num_classes=2).export(output_dir=D)
    quantize_dynamic(glob.glob(D+"*.onnx")[0],N,op_types_to_quantize=["MatMul","Gemm"],weight_type=QuantType.QInt8,per_channel=True)
mu,sd=np.array([.485,.456,.406],np.float32),np.array([.229,.224,.225],np.float32)
def onx(f):
    so=ort.SessionOptions(); so.intra_op_num_threads=4; s=ort.InferenceSession(f,so,providers=["CPUExecutionProvider"])
    def one(p): x=((np.asarray(Image.open(p).convert("RGB").resize((512,512),Image.BILINEAR),np.float32)/255-mu)/sd).transpose(2,0,1)[None]; b,l=s.run(None,{"input":x})[:2]; q=1/(1+np.exp(-l[0][:,:2])); return np.r_[q.max(0),b[0][q.max(1).argmax()]]
    with TP(40) as t: return {k:np.stack(list(t.map(one,v))) for k,v in SET.items()}
def marks(p):
    """Centres of the yellow measuring crosses drawn on a TCIA image, 0..1."""
    a=cv2.imread(p); h=cv2.cvtColor(a,cv2.COLOR_BGR2HSV); m=((h[...,0]>20)&(h[...,0]<38)&(h[...,1]>120)&(h[...,2]>120)).astype(np.uint8); n,_,st,c=cv2.connectedComponentsWithStats(m,connectivity=8); H,W=m.shape
    ok=lambda x,y,w,q,ar:8<=w<=24 and 8<=q<=24 and abs(w-q)<=3 and ar<=.5*w*q and .12*W<x<.85*W and m[y+q//2-1:y+q//2+2,x:x+w].max(0).mean()>.9 and m[y:y+q,x+w//2-1:x+w//2+2].max(1).mean()>.9
    return np.array([c[i]/[W,H] for i in range(1,n) if ok(*st[i])])
with TP(40) as t: MK=list(t.map(marks,SET["tcia"]))
def position(x):
    """Images with 2+ crosses: does the best box cover the middle of the crosses? Chance: the same boxes given to other images."""
    k=[i for i,m in enumerate(MK) if len(m)>1]; c=np.array([MK[i].mean(0) for i in k]); B=x["tcia"][k,2:]; g=G["tcia"][k]; hit=lambda B:(abs(c-B[:,:2])<B[:,2:]/2).all(1); r=np.random.default_rng(0)
    return dict(images=len(k),people=len(set(g)),covered=ci(hit(B),g),chance=round(float(np.mean([hit(B[r.permutation(len(k))]).mean() for _ in range(200)])),3))
old,new=onx(O+"onnx/lesion_int8.onnx"),onx(N); t0=json.load(open(O+"lesion.json"))["cutoff"]; q=lambda x:float(np.quantile(top(x["byra"]),.8)); cut=q(new)
au=lambda x:dict(korea_vs_poland=round(sep(x["byra"],x["smc"]),3),korea_vs_iran=round(sep(x["behsof"],x["smc"]),3),usa_vs_iran=round(sep(x["behsof"],x["tcia"]),3),HCC_vs_hemangioma=ci_auc(mal(x["smc"])))
def ci_auc(m,n=500):
    r=np.random.default_rng(0); g=G["smc"]; U=np.unique(g); ix={u:np.where(g==u)[0] for u in U}; o=[]
    for _ in range(n): i=np.concatenate([ix[u] for u in r.choice(U,len(U))]); o.append(roc_auc_score(hcc[i],m[i]))
    return [round(float(v),3) for v in(roc_auc_score(hcc,m),*np.percentile(o,[2.5,97.5]))]
out=dict(onnxruntime=ort.__version__,picked=best,seed=seed,cutoff=cut,images={k:len(v) for k,v in SET.items()}|dict(korea_HCC=int(hcc.sum())),v3_1_0=dict(cutoff=cut,**rates(new,cut),auroc=au(new),position=position(new)),v3_0_0=dict(cutoff=t0,**rates(old,t0),auroc=au(old),position=position(old)),v3_0_0_at_the_same_rule=dict(cutoff=q(old),**rates(old,q(old))),recipes=REC)
json.dump(out,open(O+"lesion31.json","w"),indent=1); np.savez(O+"lesion31.npz",**new); print(json.dumps(out,indent=1))
