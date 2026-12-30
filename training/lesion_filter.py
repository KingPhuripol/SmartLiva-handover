"""3.6.0: drop lesion boxes outside the liver outline. Does it lose real lesions? The lesion model and its cut-off do not change.
  python training/lesion_filter.py OUTLINE.onnx NAME     (from the repo root, with ONNX Runtime 1.23.2; adds NAME to lesion_filter.json)
Run it twice: with weights/app/liver_outline.onnx, and with an outline that saw only LUS-7Seg (outline_wide.py, recipe s), which shows a scanner the outline never saw.
Known lesion position: Zenodo 7272660 (mass drawn by the source) and the American images with measuring crosses. The other sets only say whether the patient has a lesion.
Filters: keep a box if its centre is in the area or at least 25% of the box is. The area is the outline, the outline with its dents filled (used), or the outline widened by 5% of the image width. Or: keep if 10% of the box is in the outline. The last one, both rules together, was added after the first four had been scored."""
import os,sys; os.environ["OMP_NUM_THREADS"]="1"; sys.path.insert(0,"backend")
import glob,json,numpy as np,cv2,onnxruntime as ort; from pathlib import Path; from functools import lru_cache; from multiprocessing import Pool; from PIL import Image; cv2.setNumThreads(1)
import src.onnx_model as OM,src.workflow.specialists.lesion as L,src.models.segmentation.seg_contour as SC
@lru_cache(maxsize=None)
def ses(p): o=ort.SessionOptions(); o.intra_op_num_threads=1; return ort.InferenceSession(str(p),o,providers=["CPUExecutionProvider"])
L.session=OM.session=ses; SC.LIVER_OUTLINE_PATH=Path(sys.argv[1]); CUT=L._cutoff(); R=os.environ["SMARTLIVA_DATA"]+"/"; RUN=os.environ["SMARTLIVA_RUN"]+"/"
F=("dents filled (used)","outline as drawn","10% of the box","widened by 5%","dents filled and 10% of the box")
r=np.random.default_rng(0); S=[(c,f,c+f.split("/")[-2]) for c,d in(("HCC","HCC/HCC_clean*"),("Hem","Hemangioma/Hem_clean*")) for f in sorted(glob.glob(R+f"SMC-LUD/extracted/original_data/{d}/*/*.*"))]; S=[S[i] for i in np.sort(r.choice(len(S),1200,replace=False))]
r=np.random.default_rng(0); LU=[str(r.choice(sorted(glob.glob(R+f"LUS-7Seg/{p}/*/*.jpg")))) for p in sorted(json.load(open(RUN+"outline_split.json"))["test_patients"])]
J=[("poland",f,f.split("/")[-2]) for p in sorted(glob.glob(R+"Fatty/extracted/by_patient/*")) for f in sorted(glob.glob(p+"/*.png"))[::4]]+S+[("usa",f,os.path.basename(f).split("_")[0]) for f in sorted(glob.glob(R+"TCIA-liver/png/*.png"))]+[("healthy",f,f) for f in LU]+[("zen"+c[0],f,f) for c in("Benign","Malignant","Normal") for f in sorted(glob.glob(f"{R}7272660/{c}/{c}/image/*"))]
def marks(p):  # yellow measuring crosses, same as lesion_test.py
    a=cv2.imread(p); h=cv2.cvtColor(a,cv2.COLOR_BGR2HSV); m=((h[...,0]>20)&(h[...,0]<38)&(h[...,1]>120)&(h[...,2]>120)).astype(np.uint8); n,_,st,c=cv2.connectedComponentsWithStats(m,connectivity=8); H,W=m.shape
    ok=lambda x,y,w,q,ar:8<=w<=24 and 8<=q<=24 and abs(w-q)<=3 and ar<=.5*w*q and .12*W<x<.85*W and m[y+q//2-1:y+q//2+2,x:x+w].max(0).mean()>.9 and m[y:y+q,x+w//2-1:x+w//2+2].max(1).mean()>.9
    return np.array([c[i]/[W,H] for i in range(1,n) if ok(*st[i])])
def flags(m,B):
    if m.mean()<.03: return np.ones((len(B),5),bool)
    h,w=m.shape; k=2*int(.05*w)+1; hull,wide=L.liver_area(m),cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    def share(b): x1,y1,x2,y2=(b*[w,h,w,h]).astype(int); return m[y1:y2+1,x1:x2+1].mean()
    a=np.array([[L._touches(hull,b),L._touches(m,b),share(b)>=.1,L._touches(wide,b)] for b in B],bool).reshape(-1,4); return np.c_[a,a[:,0]&a[:,2]]
def one(j):
    s,f,g=j; im=Image.open(f).convert("RGB"); b,_,p=L.predict(im); k=np.flatnonzero(p>=.03); k=k[np.argsort(-p[k])]; b,p=b[k],p[k]; m=(SC.predict_mask(im)==1).astype(np.uint8); q=np.c_[np.ones(len(k),bool),flags(m,b)]; d=dict(s=s,g=g,B=b,p=p,keep=np.stack([np.isin(np.arange(len(k)),L.select(b,p*c,.03)) for c in q.T],1).reshape(-1,6),mk=marks(f) if s=="usa" else ())
    if s in("zenB","zenM"): c=f.split("/")[-3]; q=json.load(open(f"{R}7272660/{c}/{c}/segmentation/mass/{os.path.basename(f).rsplit('.',1)[0]}.json")); q=q if np.ndim(q[0][0])>0 else [q]; d["T"]=flags(m,np.clip([np.r_[np.min(a,0)/im.size,np.max(a,0)/im.size] for a in q],0,1))
    return d
def ci(v,g,n=1000):
    v=np.asarray(v,float); r=np.random.default_rng(0); _,i=np.unique(g,return_inverse=True); a,c=np.bincount(i,v),np.bincount(i); k=r.integers(len(c),size=(n,len(c))); return [round(float(z),3) for z in(v.mean(),*np.percentile(a[k].sum(1)/c[k].sum(1),[2.5,97.5]))]
if __name__=="__main__":
    with Pool(min(120,os.cpu_count())) as p: O=p.map(one,J,chunksize=4)
    A=lambda s:[d for d in O if d["s"]==s]; flag=lambda D,i,t=CUT:np.array([bool(((d["p"]>=t)&d["keep"][:,i]).any()) for d in D]); X=[d for d in A("usa") if len(d["mk"])>1]
    def cross(d,i): c=d["mk"].mean(0); k=np.flatnonzero(d["keep"][:,i]); b=d["B"][k[0]] if len(k) else np.zeros(4); return bool((c>=b[:2]).all() and (c<=b[2:]).all())
    out={"images":{s:len(A(s)) for s in dict.fromkeys(j[0] for j in J)},"usa_images_with_crosses":len(X),"cutoff":CUT}
    for i,n in enumerate(("no filter",)+F):
        e=out[n]={}
        for s,k in(("poland","poland_flagged"),("HCC","korea_HCC_flagged"),("Hem","korea_hemangioma_flagged"),("usa","usa_images_flagged"),("healthy","china_healthy_flagged"),("zenN","zenodo_normal_flagged_seen_in_training")): D=A(s); g=[d["g"] for d in D]; v=flag(D,i); e[k]=ci(v,g); e[k+"_change"]=ci(v.astype(float)-flag(D,0),g)
        D=A("usa"); g=np.array([d["g"] for d in D]); v=flag(D,i); q=np.array([v[g==u].any() for u in np.unique(g)]); e["usa_people_flagged"]=ci(q,np.arange(len(q)))
        g=[d["g"] for d in X]; c=np.array([cross(d,i) for d in X],float); e["usa_best_box_covers_crosses"]=ci(c,g); e["usa_best_box_covers_crosses_change"]=ci(c-[cross(d,0) for d in X],g)
        T=np.concatenate([d["T"] for d in O if "T" in d]); e["zenodo_real_masses_dropped"]=[int((~T[:,i-1]).sum()) if i else 0,len(T)]; e["poland_boxes"]=int(sum(((d["p"]>=CUT)&d["keep"][:,i]).sum() for d in A("poland")))
    t=float(np.quantile([max(d["p"][d["keep"][:,1]],default=0) for d in A("poland")],.8)); out["dents filled, cut-off lowered to 80% clear in Poland (not used)"]={"cutoff":t,**{k:round(float(flag(A(s),1,t).mean()),3) for s,k in(("HCC","korea_HCC_flagged"),("Hem","korea_hemangioma_flagged"),("usa","usa_images_flagged"),("healthy","china_healthy_flagged"),("zenN","zenodo_normal_flagged_seen_in_training"))}}
    p=RUN+"lesion_filter.json"; d=json.load(open(p)) if os.path.exists(p) else {}; d[sys.argv[2]]=out; json.dump(d,open(p,"w"),indent=1,ensure_ascii=False)
    for n in("no filter",F[0]): print(sys.argv[2],n,json.dumps(out[n]))
