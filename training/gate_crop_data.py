"""Tried and not used (3.12.0): the image cache of gate_data.py, but every picture is cut to the scan area before resizing. Writes gate3/dc.npz. Run from the repository root."""
import sys,csv,glob,json,re,os,hashlib,cv2,numpy as np
from PIL import Image
from scipy.io import loadmat
from concurrent.futures import ThreadPoolExecutor as TP,ProcessPoolExecutor as PP
cv2.setNumThreads(1); W=os.environ["SMARTLIVA_RUN"]+"/"; B=os.environ["SMARTLIVA_DATA"]+"/"; os.chdir(W); O=W+"gate3/"; os.makedirs(O+"b",exist_ok=True)
def clean(a):
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY); n,l,s,_=cv2.connectedComponentsWithStats((g>=200).astype(np.uint8),connectivity=8); H=g.shape[0]; w,h,q=s[:,2],s[:,3],s[:,4]
    k=(h>.008*H)&(h<.05*H)&(w<.06*H)&(q>12)&((q/(w*h)<.85)|(h>2.5*w)); k[0]=False
    return cv2.inpaint(g,cv2.dilate(k[l].astype(np.uint8),np.ones((7,7),np.uint8)),3,cv2.INPAINT_TELEA) if k.any() else g
def small(a): return np.asarray(Image.fromarray(a).convert("L").resize((224,224),Image.BILINEAR))
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"../backend")); from src.models.segmentation.seg_contour import fan_mask
def cut(v,f):
    f=f.copy(); f[:int(len(f)*.12)]=0; ys,xs=np.where(f)
    if len(ys)<.05*f.size: return small(v)  # no scan area found: keep the whole picture
    q=v*f[...,None]; q=q[ys.min():ys.max()+1,xs.min():xs.max()+1]; h,w=q.shape[:2]; n=max(h,w); o=np.zeros((n,n,3),np.uint8); o[(n-h)//2:(n-h)//2+h,(n-w)//2:(n-w)//2+w]=q; return small(o)
def three(im):
    a=np.asarray(im.convert("RGB")); f=np.asarray(fan_mask(im.convert("RGB"))).astype(np.uint8); c=np.repeat(clean(a)[...,None],3,2); return [cut(v,f) for v in(a,a,c)]
def ld(f): return three(Image.open(f))
fl=lambda p:[f for f in sorted(glob.glob(p)) if f.lower().endswith((".jpg",".jpeg",".png",".bmp",".tif"))]
S={}; add=lambda n,f,g,c: S.__setitem__(n,(f,g,c)); r=np.random.default_rng(0)
CLS=["aorta","gallbladder","kidney","liver","ovary","pancreas","pelvis","spleen","outside"]
M={"aa":0,"gb":1,"kidney":2,"liver":3,"hepatic":3,"portal":3,"overy":4,"ovaries":4,"pancreas":5,"ub":6,"spleen":7}; key=lambda d:M.get(re.split(r"[+ ]",d.lower())[0])
R="karim_dl/x/dataset publish/"; h=lambda f:hashlib.md5(open(f,"rb").read()).hexdigest()
tr=[f for f in fl(R+"organ_classification+anomaly_detection/*/*/*") if key(f.split("/")[-2]) is not None]; te=[f for f in fl(R+"organ_classification_2/*/*") if key(f.split("/")[-2]) is not None]
with TP(48) as t: ht,he=list(t.map(h,tr)),list(t.map(h,te))
lab={}; [lab.setdefault(a,set()).add(key(f.split("/")[-2])) for f,a in zip(tr,ht)]; seen=set(he); T=[]
for f,a in zip(tr,ht):
    if a not in seen and len(lab[a])==1: seen.add(a); T.append(f)
s2=set(); te=[f for f,a in zip(te,he) if not(a in s2 or s2.add(a))]
add("karim",T,None,[key(f.split("/")[-2]) for f in T]); add("karim2",te,None,[key(f.split("/")[-2]) for f in te])
F=B+"FOCUS-7D/"; st=lambda f:(lambda s:s.rsplit("_",1)[0] if s.startswith("patient") or re.match(r"\d+_\d+$",s) else s)(os.path.basename(f).rsplit(".",1)[0])
def pick(p,n): 
    L=[f for q in p for f in fl(F+q)]; return [L[i] for i in sorted(r.permutation(len(L))[:n])]
for n,p,c,k in(("fkid",["private/segmentation/Kidney/imgs/*"],2,656),("fkid2",["private_challenge/segmentation/Kidney/imgs/*"],2,226),("fthy",["private_challenge/segmentation/Thyroid/imgs/*"],8,400),("fcar",["private/segmentation/Cardiac/imgs/*","private_challenge/segmentation/Cardiac/imgs/*"],8,400),("ffet",["private/segmentation/Fetal_Head/imgs/*","private_challenge/segmentation/Fetal_Head/imgs/*"],8,400),("fbre",["private_challenge/segmentation/Breast*/imgs/*"],8,400),("fapp",["private_challenge/classification/Appendix/*/*"],8,227),("fliv",["private_challenge/classification/Liver/*/*"],3,346)):
    L=pick(p,k); add(n,L,[st(f) for f in L],[c]*len(L))
L=json.load(open("lus_neg.json")); add("lus",L,[f.split("/")[-3] for f in L],[3]*len(L))
q=set(json.load(open("outline_split.json"))["test_patients"]); L=[str(v) for v in np.random.default_rng(0).choice(sorted(f for f in glob.glob(B+"LUS-7Seg/*/*/*.jpg") if f.split("/")[-3] in q),500,replace=False)]; add("lus2",L,[f.split("/")[-3] for f in L],[3]*len(L))
L=sorted(glob.glob(B+"7272660/*/*/image/*")); add("zenodo",L,None,[3]*len(L))
L=[str(v) for v in np.random.default_rng(0).choice(sorted(glob.glob(B+"SMC-LUD/extracted/original_data/*/*clean*/*/*.*")),500,replace=False)]; add("smc",L,[f.split("/")[-2] for f in L],[3]*len(L))
L=fl(B+"TCIA-liver/still/*"); add("tcia",L,[os.path.basename(f).split("_")[0] for f in L],[3]*len(L))
L=json.load(open("usliver_new.json")); add("usl",L,None,[3]*len(L))
for n in("fcar","ffet"):  # split by FOCUS-7D collection, so one can be left out
    f,g,_=S.pop(n)
    for s,want in(("A",False),("B",True)): i=[k for k,v in enumerate(f) if ("private_challenge" in v)==want]; add(n+s,[f[k] for k in i],[g[k] for k in i],[8]*len(i))
q=np.random.default_rng(0); rows=list(csv.DictReader(open(glob.glob(B+"FETAL_PLANES/**/*.csv",recursive=True)[0]),delimiter=";")); I=os.path.dirname(glob.glob(B+"FETAL_PLANES/**/*.png",recursive=True)[0]); sel,used=[],set()
K=[k for k in rows[0] if "lane" in k and "rain" not in k][0]; P=[k for k in rows[0] if "atient" in k][0]; J=[k for k in rows[0] if "mage" in k][0]
for p in sorted({a[K].strip() for a in rows}):  # 110 women per view, one image each
    L=[a for a in rows if a[K].strip()==p]; n=0
    for i in q.permutation(len(L)):
        if L[i][P] not in used: used.add(L[i][P]); sel.append(L[i]); n+=1
        if n==110: break
add("ffp",[f"{I}/{a[J].strip()}.png" for a in sel],["fp"+a[P] for a in sel],[8]*len(sel))
b=list(csv.DictReader(open(B+"BUSBRA/bus_data.csv"))); one={}; [one.setdefault(b[i]["Case"],b[i]) for i in q.permutation(len(b))]; L=list(one.values())[:400]; add("bbra",[f"{B}BUSBRA/Images/{a['ID']}.png" for a in L],["bb"+a["Case"] for a in L],[8]*len(L))
L=[f for f in sorted(glob.glob(B+"100-IMT-ImagesCY/**/*",recursive=True)) if f.lower().endswith(".cri")]; add("imt",L,["im"+f.split("/")[-2] for f in L],[8]*len(L))
D={}
with PP(40) as t:
    M_=loadmat(B+"Fatty/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat")["data"][0]; P=[(i,j) for i in range(55) for j in(0,3,6,9)]
    def put(n,A,y,g): A=np.array(A,np.uint8); D["o_"+n],D["x_"+n],D["c_"+n]=A[:,0],A[:,1],A[:,2]; D["y_"+n],D["g_"+n]=np.array(y),np.array(g); print(n,len(A),"groups",len(set(g)),flush=True)
    for n,(f,g,c) in S.items(): put(n,list(t.map(ld,f,chunksize=4)),c,g if g else [str(i) for i in range(len(f))])
    put("byra",[three(Image.fromarray(M_[i]["images"][j])) for i,j in P],[3]*len(P),[str(i) for i,_ in P])
np.savez(O+"dc.npz",**D)
