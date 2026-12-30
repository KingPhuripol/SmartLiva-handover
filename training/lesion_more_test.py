"""Tried and not used (3.12.0): the fusion on images from other hospitals. Run from the repository root.
  python training/lesion_more_test.py ONNX_FOLDER   (holds L, LB and MB, each with int8.onnx)"""
import sys,json; ONNX=sys.argv[1]; sys.argv=["x","weights/app/liver_outline.onnx","x"]
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from lesion_filter import *
import glob
def run(p,im):
    s=ses(p); z=s.get_inputs()[0].shape[2]; x=L.normalize(np.asarray(im.resize((z,z),Image.BILINEAR))); d,l=s.run(None,{s.get_inputs()[0].name:x})[:2]
    c,h=d[0,:,:2],d[0,:,2:4]/2; q=1/(1+np.exp(-l[0,:,:2])); k=np.argsort(-q.max(1))[:20]; return np.clip(np.hstack([c-h,c+h]),0,1)[k],q[k]
def fuse(M):
    P=[(b,s.max(),s[1]/s.sum(),j) for j,(B,S) in enumerate(M) for b,s in zip(B,S)]; P.sort(key=lambda p:-p[1]); G=[]
    for p in P:
        for g in G:
            b,q=g[0][0],p[0]; ix=max(0,min(b[2],q[2])-max(b[0],q[0]))*max(0,min(b[3],q[3])-max(b[1],q[1])); u=(b[2]-b[0])*(b[3]-b[1])+(q[2]-q[0])*(q[3]-q[1])-ix
            if u>0 and ix/u>=.6 and all(w[3]!=p[3] for w in g): g.append(p); break
        else: G.append([p])
    B=np.array([g[0][0] for g in G]); s=np.array([sum(q[1] for q in g)/len(M) for g in G]); t=np.array([sum(q[1]*q[2] for q in g)/sum(q[1] for q in g) for g in G]); return B,s*np.maximum(t,1-t),t
def one4(j):
    s,f,g=j; im=Image.open(f).convert("RGB"); m=(SC.predict_mask(im)==1).astype(np.uint8); area=L.liver_area(m); M=[run(p,im) for p in(str(L.LESION_WEIGHTS_PATH),)+tuple(f"{ONNX}/{a}/int8.onnx" for a in("L","LB","MB"))]
    d=dict(s=s,g=g,mk=marks(f) if s=="usa" else ())
    b,_,p=L.predict(im); q=np.array([L._touches(area,x) for x in b]); k=L.select(b,p*q,.0001); d["used"]=(b[k],p[k])
    b,p,t=fuse(M); q=np.array([L._touches(area,x) for x in b]); k=L.select(b,p*q,.0001); d["four"]=(b[k],p[k]); d["mal"]=t[k]
    return d
if __name__=="__main__":
    J=[j for j in J if j[0] in("poland","HCC","Hem","usa","healthy")]
    with Pool(min(120,os.cpu_count())) as p: O=p.map(one4,J,chunksize=2)
    A=lambda s:[d for d in O if d["s"]==s]; top=lambda D,n:np.array([d[n][1].max() if len(d[n][1]) else 0 for d in D]); K=(("poland","poland_flagged"),("HCC","korea_HCC_flagged"),("Hem","korea_hemangioma_flagged"),("usa","usa_images_flagged"),("healthy","china_healthy_flagged"))
    goal=(top(A("poland"),"used")>=CUT).mean(); v=np.sort(top(A("poland"),"four"))[::-1]; n=int(round(goal*len(v))); t4=float((v[n-1]+v[n])/2); out=dict(cutoff=dict(used=CUT,four=t4)); X=[d for d in A("usa") if len(d["mk"])>1]
    for n,t in(("used",CUT),("four",t4)):
        e=out[n]={k:ci(top(A(s),n)>=t,[d["g"] for d in A(s)]) for s,k in K}; D=A("usa"); g=np.array([d["g"] for d in D]); v=top(D,n)>=t; q=np.array([v[g==u].any() for u in np.unique(g)]); e["usa_people_flagged"]=ci(q,np.arange(len(q)))
        c=[bool(len(d[n][1])) and bool((d["mk"].mean(0)>=d[n][0][0][:2]).all() and (d["mk"].mean(0)<=d[n][0][0][2:]).all()) for d in X]; e["usa_best_box_covers_crosses"]=ci(c,[d["g"] for d in X])
    for s,k in K: D=A(s); out.setdefault("change",{})[k]=ci((top(D,"four")>=t4).astype(float)-(top(D,"used")>=CUT),[d["g"] for d in D])
    from sklearn.metrics import roc_auc_score as R
    for n in("used","four"): out[n]["auroc_korea_vs_poland"]=round(R(np.r_[np.zeros(len(A("poland"))),np.ones(len(A("HCC")+A("Hem")))],np.r_[top(A("poland"),n),top(A("HCC")+A("Hem"),n)]),3)
    D=A("HCC")+A("Hem"); out["four"]["auroc_HCC_vs_hemangioma"]=round(R([d["s"]=="HCC" for d in D],[d["mal"][0] if len(d["mal"]) else .5 for d in D]),3)
    json.dump(out,open("fusetest.json","w"),indent=1); print(json.dumps(out,indent=1))
