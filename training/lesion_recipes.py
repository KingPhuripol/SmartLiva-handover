"""Recipes C and D, tried for 3.1.0 and not used. Run after lesion_data.py. Also lists the US-Liver images that are new.
C = B + real Zenodo lesions pasted on healthy LUS-7Seg livers, on people not among B's 600.
D = C + US-Liver images (Apache 2.0) without a Zenodo twin. Boxes come from recipe A's model, the class from the dataset."""
import glob,json,os,cv2,numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor as P
R=os.environ["SMARTLIVA_DATA"]+"/"; O="lesion/"; LIV={"肝","肝脏","Live"}
def thumb(f):
    i=cv2.imread(f,0); y,x=np.where(i>12)
    if len(y)<100: return np.zeros(1024,np.float32)
    v=cv2.resize(i[y.min():y.max()+1,x.min():x.max()+1],(32,32),interpolation=cv2.INTER_AREA).astype("float32").ravel(); v-=v.mean(); return v/(np.linalg.norm(v)+1e-6)
def paste(a):
    i,t,s=a; r=np.random.default_rng(1000+i); c=s.split("/")[-3]; im=cv2.imread(t,0).astype("float32"); L=np.zeros(im.shape,np.uint8)
    for x in json.load(open(t[:-3]+"json"))["shapes"]:
        if x["label"] in LIV: cv2.fillPoly(L,[np.round(np.array(x["points"])).astype(np.int32)],1)
    S=cv2.imread(s,0).astype("float32"); m=json.load(open(f"{R}7272660/{c}/{c}/segmentation/mass/{os.path.basename(s).rsplit('.',1)[0]}.json")); m=m if np.ndim(m[0][0])>0 else [m]
    M=np.zeros(S.shape,np.uint8); cv2.fillPoly(M,[np.round(np.array(m[0])).astype(np.int32)],1)
    if L.sum()<5000 or M.sum()<80: return None
    k=min(im.shape[0]/S.shape[0]*r.uniform(.7,1.2),(.35*L.sum()/M.sum())**.5); S=cv2.resize(S,None,fx=k,fy=k); M=cv2.resize(M,(S.shape[1],S.shape[0]),interpolation=cv2.INTER_NEAREST)
    if r.random()<.5: S,M=S[:,::-1].copy(),M[:,::-1].copy()
    y,x=np.where(M); p=int(max(6,.15*max(np.ptp(x),np.ptp(y)))); q=np.s_[max(0,y.min()-p):y.max()+p,max(0,x.min()-p):x.max()+p]; S,M=S[q],M[q]; h,w=S.shape
    if h>=im.shape[0] or w>=im.shape[1]: return None
    yy,xx=np.where(L)
    for _ in range(60):  # a place where the lesion fits inside the liver
        z=r.integers(len(yy)); a0,b0=yy[z]-h//2,xx[z]-w//2
        if a0>=0 and b0>=0 and a0+h<=im.shape[0] and b0+w<=im.shape[1] and L[a0:a0+h,b0:b0+w][M>0].mean()>.95: break
    else: return None
    ring=cv2.dilate(M,np.ones((p,p)))-M; T=im[a0:a0+h,b0:b0+w]; u,v=S[ring>0],T[ring>0]
    if len(u)<20: return None
    g=np.clip((v.mean()+5)/(u.mean()+5),.4,2.5); A=cv2.GaussianBlur(cv2.dilate(M,np.ones((3,3))).astype("float32"),(0,0),max(1.5,p/4)); im[a0:a0+h,b0:b0+w]=T*(1-A)+np.clip(S*g,0,255)*A
    f=f"{os.getcwd()}/pasted/{i}.png"; cv2.imwrite(f,np.clip(im,0,255).astype(np.uint8)); y,x=np.where(M); return f,[[float(b0+x.min()),float(a0+y.min()),float(np.ptp(x)+1),float(np.ptp(y)+1)]],int(c=="Malignant")
def write(d,items,cats):
    os.makedirs(d,exist_ok=True); im=[];an=[]
    for i,(f,bs,k) in enumerate(items):
        n=f"{i}_{os.path.basename(f)}"; w,h=Image.open(f).size
        if not os.path.lexists(d+"/"+n): os.symlink(f,d+"/"+n)
        im.append(dict(id=i,file_name=n,width=w,height=h,src=f)); an+=[dict(id=len(an)+1+z,image_id=i,category_id=int(k),bbox=b,area=float(b[2]*b[3]),iscrowd=0) for z,b in enumerate(bs)]
    json.dump(dict(images=im,annotations=an,categories=cats),open(d+"/_annotations.coco.json","w")); print(d,"images",len(im),"boxes",len(an))
if __name__=="__main__":
    os.makedirs("pasted",exist_ok=True); r=np.random.default_rng(1); B=json.load(open(O+"Ball/train/_annotations.coco.json")); bx={}
    for a in B["annotations"]: bx.setdefault(a["image_id"],[]).append((a["bbox"],a["category_id"]))
    Z=[(i["src"],[b for b,_ in bx.get(i["id"],[])],bx[i["id"]][0][1] if i["id"] in bx else -1) for i in B["images"]]
    used={f.split("/")[-3] for f in json.load(open("lus_neg.json"))}; pool=[p for p in json.load(open("outline_split.json"))["train_patients"] if p not in used]
    tgt=[str(r.choice(sorted(glob.glob(R+f"LUS-7Seg/{p}/*/*.jpg")))) for p in r.choice(pool,600,replace=False)]; src=[[f for f,_,c in Z if c==k] for k in(0,1)]
    zf=sorted(glob.glob(R+"7272660/*/*/image/*")); uf=sorted(glob.glob(R+"US-Liver/extracted/*/*"))
    with P(48) as p: X=[a for a in p.map(paste,[(i,t,str(r.choice(src[1-i%2]))) for i,t in enumerate(tgt)]) if a]; zv,uv=(np.stack(list(p.map(thumb,q))) for q in(zf,uf))
    new=[f for f,s in zip(uf,(uv@zv.T).max(1)) if s<.9]; json.dump(new,open("usliver_new.json","w")); print("pasted",len(X),"US-Liver images without a Zenodo twin",len(new))
    from rfdetr import RFDETRSmall
    m=RFDETRSmall(pretrain_weights=O+"runs/Aall/last_ema.pth",num_classes=2); U=[]
    for f in new:
        q=m.predict(Image.open(f).convert("RGB"),threshold=.3)
        if len(q.confidence): x0,y0,x1,y1=map(float,q.xyxy[q.confidence.argmax()]); U.append((f,[[x0,y0,x1-x0,y1-y0]],int("/Malignant/" in f)))
    for a,I in(("C",Z+X),("D",Z+X+U)):
        write(O+a+"all/train",I,B["categories"])
        if not os.path.lexists(O+a+"all/valid"): os.symlink(os.path.abspath(O+"Aall/valid"),O+a+"all/valid")
