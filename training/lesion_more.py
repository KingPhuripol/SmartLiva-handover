"""Tried and not used (3.12.0): three more lesion models with outlines, and their fusion with the one in use.
  lesion_more.py pre SIZE (L, M) | run ARM FOLD | score      ARM: L, LB, MB. Folds S0 to S4 come from lesion_seg_arm.py
Results: results/lesion_outline.json"""
import csv,json,os,sys,cv2,numpy as np; sys.argv,a=[sys.argv[0]],sys.argv; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import lesion_mask as L; from PIL import Image
import rfdetr; NET={"L":rfdetr.RFDETRSegLarge,"M":rfdetr.RFDETRSegMedium}; B=os.environ.get("SMARTLIVA_DATA","data")+"/BUSBRA/"
TR=dict(epochs=20,batch_size=16,grad_accum_steps=1,lr=1e-4,lr_encoder=1.5e-4,lr_scheduler="cosine",warmup_epochs=1.0,num_workers=8,tensorboard=False,run_test=False,seed=0)
def busbra(d):
    rows=list(csv.DictReader(open(B+"bus_data.csv"))); cases=np.random.default_rng(0).permutation(sorted({r["Case"] for r in rows})); va=set(cases[:60])
    for p in("train","valid"):
        os.makedirs(f"{d}/{p}",exist_ok=True); j=dict(images=[],annotations=[],categories=[dict(id=0,name="benign"),dict(id=1,name="malignant")])
        for r in rows:
            if (r["Case"] in va)!=(p=="valid"): continue
            f=r["ID"]+".png"; m=cv2.imread(B+"Masks/"+f.replace("bus_","mask_"),0); assert m is not None,f; q=[c for c in cv2.findContours((m>127).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0] if len(c)>=4]
            if not q: continue
            if not os.path.lexists(f"{d}/{p}/{f}"): os.symlink(os.path.abspath(B+"Images/"+f),f"{d}/{p}/{f}")
            n=len(j["images"]); x,y,w,h=cv2.boundingRect(np.concatenate(q)); j["images"].append(dict(id=n,file_name=f,width=m.shape[1],height=m.shape[0])); j["annotations"].append(dict(id=n,image_id=n,category_id=int(r["Pathology"].lower().startswith("m")),bbox=[x,y,w,h],area=float((m>127).sum()),iscrowd=0,segmentation=[c.ravel().tolist() for c in q]))
        json.dump(j,open(f"{d}/{p}/_annotations.coco.json","w")); print(p,len(j["images"]),"malignant",sum(z["category_id"] for z in j["annotations"]),flush=True)
def pre(z): d="lesion/busbra_"+z; busbra(d); NET[z](num_classes=2).train(dataset_dir=d,output_dir=f"lesion/runs/pre{z}",**TR)
def run(arm,k):
    N=NET[arm[0]]; o=f"lesion/runs/{arm}{k}"; w=dict(pretrain_weights=f"lesion/runs/pre{arm[0]}/last_ema.pth") if arm.endswith("B") else {}
    N(num_classes=2,**w).train(dataset_dir=f"lesion/S{k}",output_dir=o,**TR); m=N(pretrain_weights=o+"/last_ema.pth",num_classes=2); out=[]
    for i in np.where(L.FO==k)[0]:
        im=Image.open(L.FS[i]).convert("RGB"); r=m.predict(im,threshold=.001); t=L.mask(L.FS[i],(im.height,im.width)).astype(bool) if L.C[i]>=0 else None
        for q in np.argsort(-r.confidence)[:20]:
            iou=bi=0.; p=r.xyxy[q]
            if t is not None: u=r.mask[q]; iou=(u&t).sum()/max((u|t).sum(),1); ys,xs=np.where(t); w=[xs.min(),ys.min(),xs.max()+1,ys.max()+1]; ix=max(0,min(w[2],p[2])-max(w[0],p[0]))*max(0,min(w[3],p[3])-max(w[1],p[1])); bi=ix/((w[2]-w[0])*(w[3]-w[1])+(p[2]-p[0])*(p[3]-p[1])-ix)
            out.append((i,r.confidence[q],r.class_id[q],iou,bi,*p))
    np.save(f"lesion/last_{arm}_{k}.npy",np.array(out)); print("done",arm,k,flush=True)
def one(X):
    """one row per box: image, score, share malignant, mask iou, box iou, box"""
    X=X[X[:,2]<2]; _,f,v=np.unique(np.c_[X[:,0],np.round(X[:,5:],1)],axis=0,return_index=True,return_inverse=True); v=v.ravel(); s=np.zeros((len(f),2)); np.maximum.at(s,(v,X[:,2].astype(int)),X[:,1]); return np.c_[X[f,0],s.max(1),s[:,1]/s.sum(1),X[f,3:5],X[f,5:]]
def fuse(M):
    out=[]; n=len(M)
    for i in range(len(L.C)):
        P=np.concatenate([np.c_[m[m[:,0]==i],np.full((m[:,0]==i).sum(),j)] for j,m in enumerate(M)]); P=P[np.argsort(-P[:,1])]; G=[]
        for p in P:
            for g in G:
                b=g[0]; ix=np.clip(min(b[7],p[7])-max(b[5],p[5]),0,None)*np.clip(min(b[8],p[8])-max(b[6],p[6]),0,None); u=(b[7]-b[5])*(b[8]-b[6])+(p[7]-p[5])*(p[8]-p[6])-ix
                if ix/u>=.6 and all(q[9]!=p[9] for q in g): g.append(p); break
            else: G.append([p])
        for g in G: g=np.array(g); s=g[:,1].sum()/n; t=(g[:,1]*g[:,2]).sum()/g[:,1].sum(); out+=[(i,s*(1-t),0,*g[0,3:5]),(i,s*t,1,*g[0,3:5])]
    return np.array(out)
def used():
    R=np.concatenate([np.load(f"lesion/mask_{k}.npy") for k in range(5)]); X=[]
    for k in range(5):
        z=np.load(f"lesion/box_{k}.npz"); e=np.r_[0,np.cumsum(z["n"])]; X+=[z["P"][e[j]:e[j+1]][np.argsort(-z["P"][e[j]:e[j+1],4])][:20,:4] for j in range(len(z["q"]))]
    X=np.concatenate(X); assert len(X)==len(R); return np.c_[R,X]
def score():
    A={n:np.concatenate([np.load(f"lesion/last_{n}_{k}.npy") for k in range(5)]) for n in("L","LB","MB")}; U=used(); r=dict(used=L.table(U[:,:5],3)); print("used",r["used"],flush=True)
    for n,x in A.items(): r[n]=dict(outline=L.table(x[:,:5],3),box=L.table(x[:,:5],4)); print(n,json.dumps(r[n]),flush=True)
    r["fusion of four"]=L.table(fuse([one(U)]+[one(x) for x in A.values()]),3); print("fusion",json.dumps(r["fusion of four"])); json.dump(r,open("lesion/score_last.json","w"),indent=1)
if __name__=="__main__": {"pre":lambda:pre(a[2]),"run":lambda:run(a[2],int(a[3])),"score":score}[a[1]]()
