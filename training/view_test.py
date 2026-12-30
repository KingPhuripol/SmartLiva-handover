"""The exported scan-view model, run through the app's own code.
  python view_test.py      (in the folder with view.onnx, view_0.json, view.npz and outline_split.json; writes view.json)
LUS-7Seg test people: does the exported file answer as the trained model did?
Bangladesh (Karim et al.): folders that name a structure stand in for a view: gallbladder = GBH, hepatic veins = SPH, portal vein = FPH or LHP. A rough check, because no other open set has view labels.
Poland, South Korea, USA: only how often it is not sure."""
import os; os.environ["OMP_NUM_THREADS"]="1"; os.environ["SMARTLIVA_WEIGHTS"]=os.getcwd()
import collections,glob,json,sys,numpy as np; from multiprocessing import Pool; from functools import lru_cache; from PIL import Image; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"../backend"))
import cv2,onnxruntime as ort,src.models.view as V; cv2.setNumThreads(1); R=os.environ["SMARTLIVA_DATA"]+"/"; K=os.environ["SMARTLIVA_KARIM"]+"/"
@lru_cache(maxsize=None)
def ses(p): o=ort.SessionOptions(); o.intra_op_num_threads=1; return ort.InferenceSession(str(p),o,providers=["CPUExecutionProvider"])
V.session=ses; pic=lambda p:[f for f in sorted(glob.glob(p)) if f.lower().endswith((".jpg",".jpeg",".png",".bmp"))]
r=json.load(open("view_0.json")); C=r["classes"]; json.dump({"classes":C,"cutoff":0.0},open("view.json","w"))
def one(f): d=V.read_view(Image.open(f).convert("RGB")); return d["code"],d["score"]
if __name__=="__main__":
    q=set(json.load(open("outline_split.json"))["test_patients"]); L=[f[:-4]+"jpg" for f in sorted(glob.glob(R+"LUS-7Seg/*/*/*.json")) if f.split("/")[-3] in q]; S={"china":L}
    for n,w in(("GB","gallbladder"),("[Hh]epatic","hepatic veins"),("[Pp]ortal","portal vein")): S["bangladesh "+w]=pic(K+f"organ_classification_2/{n}/*")
    g=np.random.default_rng(0); S["poland"]=[f for p in sorted(glob.glob(R+"Fatty/extracted/by_patient/*")) for f in pic(p+"/*")[::4]]; S["south korea"]=[str(f) for f in g.choice(sorted(glob.glob(R+"SMC-LUD/extracted/original_data/*/*clean*/*/*.*")),400,replace=False)]; S["usa"]=pic(R+"TCIA-liver/still/*")
    with Pool(100) as p: A={k:p.map(one,v,chunksize=4) for k,v in S.items()}
    cut=r["cutoff"]; t=[f.split("/")[-2] for f in L]; out={"images":len(L),"accuracy":round(float(np.mean([a==b for (a,_),b in zip(A["china"],t)])),4),"not_sure":round(float(np.mean([s<cut for _,s in A["china"]])),3)}; r["exported_file_on_the_test_people"]=out
    want={"bangladesh gallbladder":{"GBH"},"bangladesh hepatic veins":{"SPH"},"bangladesh portal vein":{"FPH","LHP"}}; r["other_hospitals"]={}
    for k,v in A.items():
        if k=="china": continue
        sure=[a for a,s in v if s>=cut]; e={"images":len(v),"not_sure":round(1-len(sure)/len(v),3),"named":dict(collections.Counter(sure).most_common())}
        if k in want: e["expected"]=sorted(want[k]); e["as_expected_all_images_ignoring_cutoff"]=round(float(np.mean([a in want[k] for a,_ in v])),3); e["as_expected_when_sure"]=round(float(np.mean([a in want[k] for a in sure])),3) if sure else None
        r["other_hospitals"][k]=e
    json.dump(r,open("view.json","w"),indent=1,ensure_ascii=False); print(json.dumps({"china":out,**r["other_hospitals"]},indent=0))
