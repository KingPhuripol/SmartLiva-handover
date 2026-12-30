"""Fat grade S0-S3 (experimental): frozen DINOv3-L and the first 6 blocks of DINOv3-S, ridge regression on the square root of fat %, one score, three cut-offs.
Poland (Byra 2018, 55 patients, biopsy) + China (FOCUS-7D liver, 346 images, label by readers). China counts a quarter as much as Poland; its fatty and non-fatty images get the mean value of the Polish patients with and without fat.
Patches are averaged over the liver outline, found with the app's own code and weights/app/liver_outline.onnx. Run from the repo root."""
import os; RUN,DATA=os.environ["SMARTLIVA_RUN"],os.environ["SMARTLIVA_DATA"]  # working folder, raw data folder
import glob,json,sys,numpy as np,torch,timm,cv2,onnx,onnxruntime as ort
from scipy.io import loadmat
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from sklearn.metrics import roc_auc_score as auc
from concurrent.futures import ThreadPoolExecutor as TP
sys.path.insert(0,"backend"); from src.models.segmentation.seg_contour import predict_mask; from src.workflow.specialists.fatty_liver import liver_weights
D="cuda:0"; NAMES=("vit_small_patch16_dinov3.lvd1689m","vit_large_patch16_dinov3.lvd1689m"); DIM=(384,1024)
def lw(A):  # header blacked out, as in the app
    A=[np.array(a) for a in A]; [a[:int(.12*len(a))].fill(0) for a in A]
    with TP(16) as t: r=list(t.map(lambda a:liver_weights((predict_mask(np.asarray(a))==1).astype(np.uint8)),A))
    print("no outline found: %d of %d"%(sum(not f for _,f in r),len(r)),flush=True); return np.concatenate([w for w,_ in r])
def crop(a): h,w=a.shape; return cv2.resize(a[int(.12*h):int(.95*h),int(.08*w):int(.92*w)],(256,256),interpolation=cv2.INTER_AREA)
M=loadmat(DATA+"/Fatty/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat")["data"][0]; fat=np.array([float(np.squeeze(r["fat"])) for r in M]); N=len(M)
pl=np.stack([[crop(i) for i in r["images"]] for r in M]); K=pl.shape[1]; pw=lw([i for r in M for i in r["images"]]); G=np.digitize(fat,[5,33.5,66.5]); yp=fat>=5
fs=[f for c in "01" for f in sorted(glob.glob(f"{DATA}/FOCUS-7D/private_challenge/classification/Liver/{c}/*"))]; cn=np.stack([crop(cv2.imread(f,0)) for f in fs]); cw=lw([cv2.imread(f,0) for f in fs]); yc=np.array([f.split("/")[-2]=="1" for f in fs])
q=np.stack([cv2.resize(a,(48,48),interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for a in cn]); q=(q-q.mean(1,keepdims=True))/q.std(1,keepdims=True)/48; gc=np.arange(len(cn))  # near-copies share a group
for i,j in zip(*np.where(np.triu(q@q.T,1)>.93)): gc[gc==gc[j]]=gc[i]
class Net(torch.nn.Module):
    """in: float [N,1,256,256], grey 0-255, and [N,1,16,16], how much of each patch is liver. out: score; >= 0 means fat likely (cut-off already subtracted)."""
    def __init__(s): super().__init__(); s.m=torch.nn.ModuleList([timm.create_model(k,pretrained=True,num_classes=0,img_size=256) for k in NAMES]); s.m[0].blocks=s.m[0].blocks[:6]; [s.register_buffer(k,v) for k,v in dict(w=torch.zeros(2*sum(DIM)),b=torch.zeros(1),mu=torch.tensor((.485,.456,.406)).view(1,3,1,1),sd=torch.tensor((.229,.224,.225)).view(1,3,1,1)).items()]
    def f(s,x,l):
        x=(torch.cat([x,x,x],1)/255-s.mu)/s.sd; l=l.flatten(1)[...,None]+1e-6; o=[]
        for m in s.m: h=m.forward_features(x); o+=[h[:,0],(h[:,m.num_prefix_tokens:]*l).sum(1)/l.sum(1)]
        return torch.cat(o,1)
    def forward(s,x,l): return s.f(x,l)@s.w+s.b
n=Net().to(D).eval()
def run(q,A,W):
    with torch.no_grad(): return np.concatenate([q(torch.tensor(A[i:i+64]).to(D).float()[:,None],torch.tensor(W[i:i+64]).to(D).float()).cpu().numpy() for i in range(0,len(A),64)])
FP=run(n.f,pl.reshape(-1,256,256),pw).reshape(N,K,-1); FC=run(n.f,cn,cw)
T=np.sqrt(fat); CW=.25; LAM=.3; PARTS=(slice(0,2*DIM[0]),slice(2*DIM[0],None))
def ridge(P,C,a,c):
    d=P.shape[-1]; A=P[a].astype(float); m=A.reshape(-1,d); mu,sd=m.mean(0),m.std(0)+1e-6; B=np.concatenate([((A-mu)/sd).mean(1),(C[c]-mu)/sd])/np.sqrt(d)
    y=np.r_[T[a],np.where(yc[c],T[a][yp[a]].mean(),T[a][~yp[a]].mean())]; w=np.r_[np.ones(len(a)),np.full(len(c),CW*len(a)/len(c))]; y0=(y*w).sum()/w.sum(); s=np.sqrt(w)
    v=B.T@(s*np.linalg.solve(s[:,None]*(B@B.T)*s+LAM*np.eye(len(y)),s*(y-y0)))/np.sqrt(d)/sd; return v,y0-mu@v
def fit(a,c): r=[ridge(FP[...,k],FC[:,k],a,c) for k in PARTS]; return np.concatenate([v for v,_ in r])/2,np.mean([b for _,b in r])  # mean of the two regressions
allp,allc=np.arange(N),np.arange(len(yc)); sp,sc=np.zeros(N),np.zeros(len(yc)); R=10
from joblib import Parallel,delayed
def cv(X,a,b,x,y): v,c=fit(a,b); q=X[x]@v+c; return y,x,q.mean(1) if q.ndim>1 else q
for y,x,q in Parallel(32)([delayed(cv)(FP,a,allc,b,0) for r in range(R) for a,b in StratifiedKFold(5,shuffle=True,random_state=r).split(G,G)]+[delayed(cv)(FC,allp,a,b,1) for r in range(R) for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=r).split(yc,yc,gc)]): (sp,sc)[y][x]+=q/R
# cut-off: finds 80% of the biopsy-proven fatty patients
th=float(np.quantile(sp[yp],.2)); v,c=fit(allp,allc); n.w.copy_(torch.tensor(v).float()); n.b.copy_(torch.tensor([c-th]).float()); sp-=th; sc-=th
# Cut 1 finds 80% of fatty patients; cuts 2 and 3 match the share of each grade. In testing, cuts come from inner folds of the training patients.
def cuts(s,g): return np.array([np.quantile(s[g>0],.2),*np.quantile(s,[(g<k).mean() for k in(2,3)])])
def oof(a,seed):
    o=np.zeros(len(a))
    for p,q in StratifiedKFold(5,shuffle=True,random_state=seed).split(a,G[a]): v,c=fit(a[p],allc); o[q]=(FP[a[q]]@v+c).mean(1)
    return o
def kap(g,p): d=np.subtract.outer(np.arange(4),np.arange(4))**2; o=np.histogram2d(g,p,bins=[np.arange(5)-.5]*2)[0]; return 1-(d*o).sum()/(d*np.outer(o.sum(1),o.sum(0))/o.sum()).sum()
def split(j):
    r,a,b=j; v,c=fit(a,allc); s=FP[b]@v+c; k=np.maximum.accumulate(cuts(oof(a,100+r),G[a])); return r,b,s,np.digitize(s.mean(1),k),np.digitize(s[:,0],k)
SS,PG,P1=np.zeros((R,N,K)),np.zeros((R,N),int),np.zeros((R,N),int)
for r,b,s,p,p1 in Parallel(32)(delayed(split)((r,a,b)) for r in range(R) for a,b in StratifiedKFold(5,shuffle=True,random_state=r).split(G,G)): SS[r,b],PG[r,b],P1[r,b]=s,p,p1
rg=np.random.default_rng(0)
BT=[np.concatenate([rg.choice(np.where(G==k)[0],(G==k).sum()) for k in range(4)]) for _ in range(1000)]; al=np.arange(N)
def g3(f): o=[f(i) for i in BT]; return [round(float(q),2) for q in(f(al),*np.percentile(o,[2.5,97.5]))]
def grade(S,P): return {**{f"auroc_S{k}_or_more":g3(lambda i:np.mean([auc(G[i]>=k,s[i]) for s in S])) for k in(1,2,3)},"kappa_quadratic":g3(lambda i:np.mean([kap(G[i],p[i]) for p in P])),"exact_grade":g3(lambda i:(P[:,i]==G[i]).mean()),"within_one_grade":g3(lambda i:(abs(P[:,i]-G[i])<=1).mean()),"confusion_rows_true_S0_S3":(np.stack([[(P[:,G==t]==q).mean() for q in range(4)] for t in range(4)])).round(2).tolist()}
def ci(f,y,s,g=None):
    o=[]; g=np.arange(len(y)) if g is None else g; U=np.unique(g); ix={u:np.where(g==u)[0] for u in U}
    while len(o)<1000:
        i=np.concatenate([ix[u] for u in rg.choice(U,len(U))])
        if 0<y[i].sum()<len(i): o.append(f(y[i],s[i]))
    return [round(float(q),2) for q in(f(y,s),*np.percentile(o,[2.5,97.5]))]
rep=lambda y,s,g=None:dict(n=len(y),fat=int(y.sum()),auroc=ci(auc,y,s,g),sens=ci(lambda y,s:(s[y]>=0).mean(),y,s,g),spec=ci(lambda y,s:(s[~y]<0).mean(),y,s,g))
res={"Poland, 55 patients, biopsy, cross-validated":{**rep(yp,sp),"note":"cut-off set on these same patients, so sensitivity is 80% by design and specificity is optimistic. The grade tables below set it without the tested patients"},"China, 346 images, reader label, cross-validated by image":rep(yc,sc,gc)}
res["Poland grades, mean of 10 frames"]=grade(SS.mean(2),PG); res["Poland grades, one frame"]=grade(SS[:,:,0],P1); C3=np.maximum.accumulate(cuts(sp,G)); print("cuts",C3)
res["China, fatty images by grade S0-S3"]=[round(float((np.digitize(sc[yc],C3)==k).mean()),2) for k in range(4)]; res["China, non-fatty images by grade S0-S3"]=[round(float((np.digitize(sc[~yc],C3)==k).mean()),2) for k in range(4)]
res["Poland: share called fatty by fat %"]={k:round(float((sp[G==i]>=0).mean()),2) for i,k in enumerate(("<5","5-33","34-66",">66"))}
# Healthy people from LUS-7Seg, one image each. No fat labels: a flag is only presumed false.
H={}
for q in("RH","SPH","LHP"):
    L=[sorted(glob.glob(f"{p}/{q}/*.jpg"))[:1] for p in sorted(glob.glob(DATA+"/LUS-7Seg/*"))]; L=[l[0] for l in L if l]; L=[L[i] for i in np.random.default_rng(0).permutation(len(L))[:400]]
    H[q]=round(float((run(n,np.stack([crop(cv2.imread(f,0)) for f in L]),lw([cv2.imread(f,0) for f in L]))>=0).mean()),2)
res["Healthy Chinese people called fatty, 400 images per view"]=H
print(json.dumps(res,indent=1)); os.makedirs(RUN+"/models",exist_ok=True); p=RUN+"/models/fat_dinov3l.onnx"; I=np.concatenate([pl[:,0],cn[::8]]); Q=np.concatenate([pw[::K],cw[::8]]); t=run(n,I,Q); assert auc(np.r_[yp,yc[::8]],t)>.8,'weights not loaded'
torch.onnx.export(n.cpu(),(torch.zeros(2,1,256,256),torch.ones(2,1,16,16)),p,input_names=["image","liver"],output_names=["score"],dynamic_axes={"image":{0:"n"},"liver":{0:"n"},"score":{0:"n"}},opset_version=17,dynamo=False)
so=ort.SessionOptions(); so.intra_op_num_threads=16; import onnx.helper as oh,onnx.numpy_helper as nh; g=onnx.load(p)  # store big weights as fp16, compute in fp32
for i,w in enumerate(list(g.graph.initializer)):
    if w.data_type==1 and np.prod(w.dims)>1000: h=nh.from_array(nh.to_array(w).astype(np.float16),w.name+"_fp16"); g.graph.initializer.remove(w); g.graph.initializer.append(h); g.graph.node.insert(0,oh.make_node("Cast",[h.name],[w.name],to=1))
onnx.save(g,p); e=ort.InferenceSession(p,so,providers=["CPUExecutionProvider"]); o=np.concatenate([e.run(None,{"image":I[i:i+32].astype(np.float32)[:,None],"liver":Q[i:i+32]})[0] for i in range(0,len(I),32)])
assert abs(o-t).max()<.02 and ((o>=0)==(t>=0)).mean()>.99,(abs(o-t).max()); print("ONNX matches PyTorch, max gap %.4f"%abs(o-t).max())
json.dump(dict(status="experimental",task="fat grade S0-S3 from one B-mode image",output="score. Grade = number of grade_cuts at or below the score: 0 = S0 (<5% fat), 1 = S1 (5-33%), 2 = S2 (34-66%), 3 = S3 (>66%)",grade_cuts=[0.0,*[round(float(x),4) for x in C3[1:]]],input="grey image, keep rows 12-95% and columns 8-92%, resize 256x256 (area), float 0-255. Second input: share of liver in each 16x16 patch, from the outline",train="Byra et al. 2018 (Zenodo 1009146, CC BY 4.0): 55 patients, 550 images, biopsy. FOCUS-7D liver (Zenodo 21806452, CC BY 4.0): 346 images, label by readers",threshold="cut 1 finds 80% of the cross-validated Polish patients with fat; cuts 2 and 3 match the share of each grade",backbone="timm "+" (first 6 blocks) and ".join(NAMES)+" (Meta DINOv3 License)",results=res,warning="FOCUS-7D has no patient numbers, so images of one person may be on both sides of a split. China has no grades: the cuts come from 55 Polish patients on one scanner. The recipe was picked among about 20 on those same patients, so expect a lower exact-grade figure on new patients."),open(RUN+"/models/fat_dinov3l.json","w"),indent=1)
