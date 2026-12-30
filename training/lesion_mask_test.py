"""Lesion outlines through the app's own code, on images from the USA (TCIA B-mode-and-CEUS-Liver).
Nobody outlined those lesions, but many images carry two measuring crosses placed by staff, so the outline's length along that line can be compared with the measured length. The crosses are visible to the model.
  python lesion_mask_test.py     (needs the app's lesion and outline models)"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import glob,json,sys,numpy as np,cv2; from functools import lru_cache; from multiprocessing import Pool; from PIL import Image; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"../backend"))
import onnxruntime as ort,src.workflow.specialists.lesion as L,src.models.segmentation.lesion_outline as LO,src.onnx_model as OM,src.models.segmentation.seg_contour as SC; cv2.setNumThreads(1)
@lru_cache(maxsize=None)
def ses(p): o=ort.SessionOptions(); o.intra_op_num_threads=1; return ort.InferenceSession(str(p),o,providers=["CPUExecutionProvider"])
L.session=LO.session=OM.session=ses
def marks(p):  # yellow measuring crosses, same as lesion_test.py
    a=cv2.imread(p); h=cv2.cvtColor(a,cv2.COLOR_BGR2HSV); m=((h[...,0]>20)&(h[...,0]<38)&(h[...,1]>120)&(h[...,2]>120)).astype(np.uint8); n,_,st,c=cv2.connectedComponentsWithStats(m,connectivity=8); H,W=m.shape
    ok=lambda x,y,w,q,ar:8<=w<=24 and 8<=q<=24 and abs(w-q)<=3 and ar<=.5*w*q and .12*W<x<.85*W and m[y+q//2-1:y+q//2+2,x:x+w].max(0).mean()>.9 and m[y:y+q,x+w//2-1:x+w//2+2].max(1).mean()>.9
    return np.array([c[i] for i in range(1,n) if ok(*st[i])])
def one(f):
    im=Image.open(f).convert("RGB"); r=L.evaluate_lesions(im,(SC.predict_mask(im)==1).astype(np.uint8)); b=[g for g in r["regions"] if g["shape"]=="box"]; o={g["regionId"][:-8]:np.array(g["points"])*im.size for g in r["regions"] if g["shape"]=="polygon"}; mk=marks(f); out=dict(boxes=len(b),lines=len(o),crosses=len(mk),g=os.path.basename(f).split("_")[0])
    if len(mk)==2:
        d=mk[1]-mk[0]; n=np.linalg.norm(d); c=mk.mean(0); u=d/n
        for g in b:
            q=np.array(g["points"])*im.size
            if (c>=q[0]).all() and (c<=q[1]).all() and g["regionId"] in o: P=o[g["regionId"]]; e=lambda P:float(np.ptp(P@u)/n); out.update(line=e(P),box=e(np.array([q[0],q[1],[q[0][0],q[1][1]],[q[1][0],q[0][1]]])),gap=float(np.mean([abs(cv2.pointPolygonTest(P.astype(np.float32),(float(a[0]),float(a[1])),True)) for a in mk])/n)); break
    return out
if __name__=="__main__":
    F=[f for f in sorted(glob.glob(os.environ["SMARTLIVA_DATA"]+"/TCIA-liver/still/*.*g"))]
    with Pool(100) as p: R=p.map(one,F,chunksize=4)
    X=[r for r in R if "line" in r]; q=lambda k:[round(float(v),2) for v in np.percentile([r[k] for r in X],[50,25,75])]; within=lambda k,t:round(float(np.mean([abs(r[k]-1)<=t for r in X])),3)
    print(json.dumps(dict(images=len(F),boxes=sum(r["boxes"] for r in R),boxes_with_an_outline=sum(r["lines"] for r in R),images_with_two_crosses=sum(r["crosses"]==2 for r in R),lesion_boxed=len(X),people=len({r["g"] for r in X}),outline_length_over_measured_median_and_quartiles=q("line"),box_length_over_measured=q("box"),outline_within_20_percent=within("line",.2),box_within_20_percent=within("box",.2),cross_to_outline_share_of_length=q("gap")),indent=1))
