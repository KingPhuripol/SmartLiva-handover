"""Score both arms out of fold, choose one, export it, then test it once on two other hospitals.
Rule fixed before looking: take the arm with the higher out-of-fold AUROC; if they are within 0.01, take B. Cut-off: 80% of out-of-fold normal images stay clear."""
import glob,json,os,shutil,sys,numpy as np,onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor as TP
from onnxruntime.quantization import quantize_dynamic,QuantType
from PIL import Image
from rfdetr import RFDETRSmall
from sklearn.metrics import roc_auc_score as auc
O="lesion/"; B=os.environ["SMARTLIVA_DATA"]+"/"; IX=json.load(open(O+"index.json")); C,G,FO=map(np.array,(IX["cls"],IX["group"],IX["fold"])); F=IX["files"]
co=json.load(open(O+"Aall/train/_annotations.coco.json")); src={i["id"]:i["src"] for i in co["images"]}; GT={src[a["image_id"]]:a["bbox"] for a in co["annotations"]}
pw=lambda k:O+f"runs/{k}/last_ema.pth"
def infer(k,fs):
    m=RFDETRSmall(pretrain_weights=pw(k),num_classes=2); P=[]
    with TP(16) as t:
        for i in range(0,len(fs),32): P+=[np.c_[r.xyxy,r.confidence,r.class_id] for r in m.predict(list(t.map(lambda f:Image.open(f).convert("RGB"),fs[i:i+32])),threshold=.001)]
    return P
top=lambda P:np.array([p[:,4].max() if len(p) else 0 for p in P]); mal=lambda P:np.array([(lambda a,b:a/(a+b+1e-9))(*[p[p[:,5]==c,4].max() if (p[:,5]==c).any() else 0 for c in(1,0)]) for p in P])
def iou(g,q): x,y,w,h=g; a=np.clip(np.minimum(x+w,q[:,2])-np.maximum(x,q[:,0]),0,None)*np.clip(np.minimum(y+h,q[:,3])-np.maximum(y,q[:,1]),0,None); return a/(w*h+(q[:,2]-q[:,0])*(q[:,3]-q[:,1])-a+1e-9)
def ci(f,g,n=500):
    r=np.random.default_rng(0); U=np.unique(g); ix={k:np.where(g==k)[0] for k in U}; o=[]
    for _ in range(n):
        i=np.concatenate([ix[k] for k in r.choice(U,len(U))])
        try: o.append(f(i))
        except ValueError: pass
    return [round(float(v),3) for v in(f(np.arange(len(g))),*np.nanpercentile(o,[2.5,97.5]))]
def score(P,t):
    s,m=top(P),mal(P); L=C>=0; hit=np.array([bool(len(q:=p[p[:,4]>=t]) and iou(GT[f],q).max()>=.5) if f in GT else False for p,f in zip(P,F)])
    return dict(auroc_any_lesion=ci(lambda i:auc(L[i],s[i]),G),flagged_with_lesion=ci(lambda i:(s[i][L[i]]>=t).mean(),G),clear_without_lesion=ci(lambda i:(s[i][~L[i]]<t).mean(),G),located=ci(lambda i:hit[i][L[i]].mean(),G),malignant_vs_benign_auroc=ci(lambda i:auc(C[i][L[i]]==1,m[i][L[i]]),G))
R={};cut={}
for a in "AB":
    P=[None]*len(F)
    for k in range(5):
        q=np.where(FO==k)[0]
        for i,p in zip(q,infer(f"{a}{k}",[F[i] for i in q])): P[i]=p
    cut[a]=float(np.quantile(top(P)[C<0],.8)); R[a]=dict(cutoff=cut[a],**score(P,cut[a])); print(a,R[a],flush=True)
d=R["A"]["auroc_any_lesion"][0]-R["B"]["auroc_any_lesion"][0]; best="A" if d>.01 else "B"; t=cut[best]; print("chosen",best)
m=RFDETRSmall(pretrain_weights=pw(best+"all"),num_classes=2); os.makedirs(O+"onnx",exist_ok=True); m.export(output_dir=O+"onnx"); src_=glob.glob(O+"onnx/*.onnx"); f32=[f for f in src_ if "int8" not in f][0]
quantize_dynamic(f32,O+"onnx/lesion_int8.onnx",op_types_to_quantize=["MatMul","Gemm"],weight_type=QuantType.QInt8,per_channel=True)
mu,sd=np.array([.485,.456,.406],np.float32),np.array([.229,.224,.225],np.float32)
def onx(f,fs,nc):
    so=ort.SessionOptions(); so.intra_op_num_threads=4; s=ort.InferenceSession(f,so,providers=["CPUExecutionProvider"])
    def one(p): x=((np.asarray(Image.open(p).convert("RGB").resize((512,512),Image.BILINEAR),np.float32)/255-mu)/sd).transpose(2,0,1)[None]; return (1/(1+np.exp(-s.run(None,{"input":x})[1][0][:,:nc]))).max(0)
    with TP(30) as q: return np.stack(list(q.map(one,fs)))
r=np.random.default_rng(0); q=set(json.load(open(O+"../outline_split.json"))["test_patients"]); H=[str(r.choice(sorted(glob.glob(B+f"LUS-7Seg/{p}/*/*.jpg")))) for p in sorted(q)]
S=[(f,c,c+f.split("/")[-2]) for c,d in(("HCC","HCC/HCC_clean*"),("Hem","Hemangioma/Hem_clean*")) for f in sorted(glob.glob(B+f"SMC-LUD/extracted/original_data/{d}/*/*.*"))]; S=[S[i] for i in np.sort(r.choice(len(S),1200,replace=False))]
sf=[a for a,_,_ in S]; sc=np.array([b for _,b,_ in S]); sg=np.array([c for _,_,c in S]); hg=np.arange(len(H))
def ext(h,s,t,mal): 
    a,b=h.max(1),s.max(1); y=np.r_[np.zeros(len(a)),np.ones(len(b))]; z=np.r_[a,b]; g=np.r_[[f"h{i}" for i in hg],sg]
    return dict(healthy_clear=ci(lambda i:(a[i]<t).mean(),hg),HCC_flagged=ci(lambda i:(b[i][sc[i]=="HCC"]>=t).mean(),sg),hemangioma_flagged=ci(lambda i:(b[i][sc[i]=="Hem"]>=t).mean(),sg),HCC_vs_hemangioma_auroc=ci(lambda i:auc(sc[i]=="HCC",mal(s)[i]),sg))
E=dict(images=dict(healthy_LUS7Seg=len(H),HCC=int((sc=="HCC").sum()),hemangioma=int((sc=="Hem").sum())),
 new=ext(onx(O+"onnx/lesion_int8.onnx",H,2),onx(O+"onnx/lesion_int8.onnx",sf,2),t,lambda s:s[:,1]/s.sum(1)))
z=onx(O+"onnx/lesion_int8.onnx",F[:120],2).max(1); z2=top(infer(best+"all",F[:120])); E["int8_vs_pytorch_same_answer"]=float(((z>=t)==(z2>=t)).mean())
json.dump(dict(chosen=best,cutoff=t,out_of_fold=R,other_hospitals=E),open(O+"lesion.json","w"),indent=1); print(json.dumps(E,indent=1))
