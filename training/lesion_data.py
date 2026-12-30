"""Zenodo 7272660 (CC BY 4.0) to COCO: 5 folds with look-alike images kept together, plus an 'all' set.
Arm A: Zenodo only. Arm B: adds healthy LUS-7Seg images (CC BY 4.0) to training as images without a lesion."""
import glob,json,os,cv2,numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor as TP
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
R=os.environ["SMARTLIVA_DATA"]+"/"; O="lesion/"
def ft(f): a=np.asarray(Image.open(f).convert("L").resize((64,64),Image.BILINEAR),np.float32)[6:].ravel(); a=a-a.mean(); return a/(np.linalg.norm(a)+1e-6)
F=[];C=[]
for c,k in(("Normal",-1),("Benign",0),("Malignant",1)):
    for f in sorted(glob.glob(f"{R}7272660/{c}/{c}/image/*")): F.append(f); C.append(k)
C=np.array(C)
with TP(32) as t: X=np.stack(list(t.map(ft,F)))
I,J=np.where(X@X.T>=.85); n,g=connected_components(coo_matrix((np.ones(len(I)),(I,J)),shape=(len(F),)*2)); print("images",len(F),"groups",n,"largest",np.sort(np.bincount(g))[::-1][:8])
from sklearn.model_selection import StratifiedGroupKFold
fold=np.zeros(len(F),int)
for k,(_,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=2026).split(X,C,g)): fold[b]=k
print("per fold",[np.bincount(C[fold==k]+1).tolist() for k in range(5)])
def boxes(i):
    f=F[i]; c=f.split("/")[-3]; j=f"{R}7272660/{c}/{c}/segmentation/mass/{os.path.basename(f).rsplit('.',1)[0]}.json"
    if C[i]<0: return []
    m=json.load(open(j)); m=m if np.ndim(m[0][0])>0 else [m]; return [[*np.min(p,0),*(np.max(p,0)-np.min(p,0))] for p in map(np.array,m)]
B=[boxes(i) for i in range(len(F))]; print("images with a box",sum(map(bool,B)),"boxes",sum(map(len,B)))
sp=json.load(open("lus_neg.json"))
def write(d,items):
    os.makedirs(d,exist_ok=True); im=[];an=[]
    for i,(f,bs,k) in enumerate(items):
        n=f"{i}_{os.path.basename(f)}"; w,h=Image.open(f).size
        if not os.path.lexists(d+"/"+n): os.symlink(f,d+"/"+n)
        im.append(dict(id=i,file_name=n,width=w,height=h,src=f))
        for b in bs: an.append(dict(id=len(an)+1,image_id=i,category_id=int(k),bbox=[float(v) for v in b],area=float(b[2]*b[3]),iscrowd=0))
    json.dump(dict(images=im,annotations=an,categories=[dict(id=0,name="benign",supercategory="lesion"),dict(id=1,name="malignant",supercategory="lesion")]),open(d+"/_annotations.coco.json","w"))
Z=[(F[i],B[i],C[i]) for i in range(len(F))]; N=[(f,[],-1) for f in sp]
for a,ex in(("A",[]),("B",N)):
    for k in range(5): write(f"{O}{a}{k}/train",[Z[i] for i in np.where(fold!=k)[0]]+ex); write(f"{O}{a}{k}/valid",[Z[i] for i in np.where(fold==k)[0]])
    write(f"{O}{a}all/train",Z+ex); write(f"{O}{a}all/valid",[Z[i] for i in np.where(fold==0)[0]])
json.dump(dict(files=F,cls=C.tolist(),group=g.tolist(),fold=fold.tolist()),open(O+"index.json","w"))
