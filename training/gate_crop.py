"""Tried and not used (3.12.0): gate.py on the pictures of gate_crop_data.py. gate_crop.py C|CM LEFT_OUT SEED
C = ResNet-18. CM = the same, with low-frequency brightness patterns mixed between images. Scores: gate_crop_score.py"""
import sys,os,numpy as np,torch,torchvision,timm,torch.nn.functional as F
rec,ho=sys.argv[1],sys.argv[2]; seed=int(sys.argv[3]) if len(sys.argv)>3 else 0; D="cuda"; S=224; Dn=dict(np.load("gate3/dc.npz")); MIX=rec=="CM"; NAME=rec; rec="R"; C=Dn; r=np.random.default_rng(seed)
SRC=["karim","lus","byra","fliv","zenodo","tcia","usl","fkid","fkid2","fcarA","fcarB","ffetA","ffetB","ffp","fthy","fbre","bbra","imt","fapp"]; H=ho.split("+")
V=[];y=[];s=[];cal=[]
for i,n in enumerate(SRC):
    if n in H: continue
    g=Dn["g_"+n]; u=r.permutation(np.unique(g)); cal.append(np.isin(g,u[:max(1,int(.15*len(u)))])); c=C["c_"+n]; V.append(np.stack([c,c,c] if n=="karim" else [c,Dn["x_"+n],Dn["o_"+n]],1)); y.append(Dn["y_"+n]); s.append(np.full(len(g),i))
V,y,s,cal=map(np.concatenate,(V,y,s,cal)); tr=np.where(~cal)[0]
w=np.zeros(len(y))
for c in np.unique(y):
    q=[k for k in np.unique(s) if ((s==k)&(y==c)&~cal).any()]; nc=((y==c)&~cal).sum()
    for k in q: m=(s==k)&(y==c)&~cal; w[m]=min(nc,900)**.5/len(q)/m.sum()
mu=torch.tensor([.485,.456,.406],device=D).view(1,3,1,1); sd=torch.tensor([.229,.224,.225],device=D).view(1,3,1,1); X=torch.tensor(V,device=D); Y=torch.tensor(y,device=D)
def aug(x):
    n=len(x); u=lambda a,b,*z:a+(b-a)*torch.rand(n,*z,device=D); a=u(-.35,.35); c=u(.6,1.25); f=(torch.rand(n,device=D)<.5).float()*2-1; A=torch.zeros(n,2,3,device=D); A[:,0,0]=a.cos()*c*f; A[:,0,1]=-a.sin()*c; A[:,1,0]=a.sin()*c*f; A[:,1,1]=a.cos()*c; A[:,:,2]=u(-.2,.2,2)
    x=F.grid_sample(x,F.affine_grid(A,x.shape,align_corners=False),align_corners=False).clamp(1e-4,1)**u(.5,2,1,1,1)*u(.6,1.4,1,1,1)+u(-.08,.08,1,1,1); x=x+torch.randn_like(x)*u(0,.08,1,1,1); k=(torch.rand(n,1,1,1,device=D)<.3).float(); x=x*(1-k)+F.interpolate(F.avg_pool2d(x,4),size=S,mode="bilinear")*k
    yy,xx=torch.meshgrid(torch.arange(S,device=D),torch.arange(S,device=D),indexing="ij"); p,q=u(0,S-60,1,1),u(0,S-60,1,1); b=(yy>=p)&(yy<p+60)&(xx>=q)&(xx<q+60)&(torch.rand(n,1,1,device=D)<.5); return x.masked_fill(b[:,None],0).clamp(0,1)
class Dino(torch.nn.Module):
    def __init__(z): super().__init__(); z.m=timm.create_model("vit_"+{"B":"base","G":"large"}.get(rec,"small")+"_patch16_dinov3.lvd1689m",pretrained=True,num_classes=0,img_size=S); z.f=torch.nn.Linear(2*z.m.num_features,9)
    def feat(z,x): h=z.m.forward_features(x); return torch.cat([h[:,0],h[:,z.m.num_prefix_tokens:].mean(1)],1)
    def forward(z,x): return z.f(z.feat(x))
torch.manual_seed(seed); amp=lambda: torch.autocast("cuda",torch.bfloat16); inp=lambda x:(x.repeat(1,3,1,1)-mu)/sd
W=torch.tensor(w[tr]);
def batch(k):
    i=torch.multinomial(W,k,replacement=True).numpy(); i=torch.tensor(tr[i],device=D); z=X[i,torch.randint(0,3,(k,),device=D)][:,None].float()/255
    if MIX:
        f=torch.fft.rfft2(z); A,p=f.abs(),f.angle(); q=torch.randperm(k,device=D); l=torch.rand(k,1,1,1,device=D)*(torch.rand(k,1,1,1,device=D)<.5); M=torch.zeros_like(A); b=8; M[...,:b,:b]=1; M[...,-b:,:b]=1; z=torch.fft.irfft2(torch.polar(A*(1-l*M)+A[q]*l*M,p),s=(S,S)).clamp(0,1)
    return aug(z),Y[i]
if rec=="R": m=torchvision.models.resnet18(weights="IMAGENET1K_V1"); m.fc=torch.nn.Sequential(torch.nn.Dropout(.3),torch.nn.Linear(512,9)); m=m.to(D); P=[dict(params=m.parameters(),lr=5e-4)]; N=1500; bs=64
else: m=Dino().to(D); P=[dict(params=m.m.parameters(),lr=3e-5),dict(params=m.f.parameters(),lr=1e-3)]; N=1000; bs=64
if rec in "LBG":
    from sklearn.linear_model import LogisticRegression as LR; from sklearn.preprocessing import StandardScaler as SS
    m.eval(); K=[];Q=[]
    with torch.no_grad(),amp():
        for _ in range(250): a,b=batch(128); K.append(m.feat(inp(a)).float().cpu().numpy()); Q.append(b.cpu().numpy())
    K,Q=np.concatenate(K),np.concatenate(Q); sc=SS().fit(K); c=LR(C=1e-3,max_iter=500).fit(sc.transform(K),Q); assert len(c.classes_)==9; q=c.coef_/sc.scale_; m.f.weight.data=torch.tensor(q,dtype=torch.float32,device=D); m.f.bias.data=torch.tensor(c.intercept_-(q*sc.mean_).sum(1),dtype=torch.float32,device=D)
else:
    o=torch.optim.AdamW(P,weight_decay=.05); sch=torch.optim.lr_scheduler.OneCycleLR(o,[p["lr"] for p in P],N,pct_start=.1); m.train()
    for i in range(N):
        a,b=batch(bs)
        with amp(): l=m(inp(a))
        L=F.cross_entropy(l.float(),b,label_smoothing=.1); o.zero_grad(); L.backward(); o.step(); sch.step()
m.eval()
def pr(A):
    with torch.no_grad(): return np.concatenate([torch.softmax(m(inp(torch.tensor(A[i:i+128],device=D)[:,None].float()/255)).float(),1).cpu().numpy() for i in range(0,len(A),128)])
pc=pr(np.where((s==0)[:,None,None],V[:,0],V[:,1])[cal]); yc=y[cal]; t=float(np.quantile(pc[yc!=3,3],.99)); out=dict(t=t,cal_p=pc,cal_y=yc)
TE=H if ho!="none" else ["smc","karim2","lus2","karim","byra","fkid","fcarA"]
for n in TE: out["p_"+n]=pr(C["c_"+n] if "karim" in n else Dn["x_"+n]); out["o_"+n]=pr(Dn["o_"+n])
np.savez(f"gate3/b/{NAME}_{ho}_{seed}.npz",**out)
if ho=="none": torch.save(m.state_dict(),f"gate3/b/{NAME}_{seed}.pt")
print(NAME,ho,"cut",round(t,3),"own-source livers accepted",round(float((pc[yc==3,3]>=t).mean()),2),{n:round(float((out["p_"+n][:,3]>=t).mean()),3) for n in TE},flush=True)
