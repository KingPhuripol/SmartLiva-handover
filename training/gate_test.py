"""Pick the cut-off, export the organ check, test it, and compare it with the check of 3.2.0 and earlier (old/organ_gate.onnx). The model is the average of three ResNet-18 trained from different seeds. Needs the runs of gate.py with seeds 0, 1 and 2."""
import json,numpy as np,torch,torchvision,onnx,onnxruntime as ort
from onnxruntime.transformers.float16 import convert_float_to_float16 as c16
from concurrent.futures import ThreadPoolExecutor as TP
SEED=(0,1,2); Q=.995; CLS=["aorta","gallbladder","kidney","liver","ovary","pancreas","pelvis","spleen","outside"]
Z=dict(np.load("gate3/d.npz")); X=lambda n:Z[("c_" if n=="karim2" else "x_")+n]
run=lambda h:[np.load(f"gate3/b/R_{h}_{s}.npz") for s in SEED]; cut=lambda R:float(np.mean([np.quantile(d["cal_p"][d["cal_y"]!=3,3],Q) for d in R])); avg=lambda R,n:np.mean([d["p_"+n] for d in R],0)
new=lambda p,t:p[:,3]>=t; prev=lambda p:(p.argmax(1)==3)&(p.max(1)>=.55)&(-(p*np.log(p+1e-9)).sum(1)<=1.3); f=lambda v:round(float(np.mean(v)),3)
so=ort.SessionOptions(); so.intra_op_num_threads=2; mu,sd=np.array([.485,.456,.406],np.float32),np.array([.229,.224,.225],np.float32)
def on(path,names):
    e=ort.InferenceSession(path,so,providers=["CPUExecutionProvider"]); one=lambda a:e.run(None,{"image":((np.repeat(a[None,...,None],3,3).astype(np.float32)/255-mu)/sd).transpose(0,3,1,2)})[0][0]
    with TP(16) as w: return {n:np.array(list(w.map(one,X(n)))) for n in names}
LIV={"Poland (Byra)":"byra","China (FOCUS-7D)":"fliv","China (Zenodo 7272660)":"zenodo","USA (TCIA)":"tcia","China (US-Liver)":"usl"}
KIND={"heart":"fcarA+fcarB","fetus":"ffetA+ffetB+ffp","thyroid":"fthy","breast":"fbre+bbra","appendix":"fapp","carotid":"imt"}
SRC={"heart, collection 1":"fcarA","heart, collection 2":"fcarB","fetal head, FOCUS-7D":"ffetA+ffetB","fetus, Spain":"ffp","kidney, collection 1":"fkid","kidney, collection 2":"fkid2","breast, FOCUS-7D":"fbre","breast, Brazil":"bbra"}
old=on("old/organ_gate.onnx",{"smc","lus2","karim2",*[n for T in(LIV,KIND,SRC) for h in T.values() for n in h.split("+")]})
def table(T): return {k:{"3.2.0 and earlier":f([prev(old[n]).mean() for n in h.split("+")]),"now":f([new(avg(run(h),n),cut(run(h))).mean() for n in h.split("+")]),"now, each seed alone":[f([new(avg([d],n),cut([d])).mean() for n in h.split("+")]) for d in run(h)]} for k,h in T.items()}
held={"livers accepted, source left out of training":table(LIV),"other organs let through, kind never seen in training":table(KIND),"other organs let through, kind seen but collection left out":table(SRC)}
kidney=table({"both":"fkid+fkid2"})["both"]  # Karim kidneys stay in training, so this is not an unseen kind
for v in held.values(): v["mean"]={k:f([r[k] for r in v.values()]) for k in("3.2.0 and earlier","now")}
# The model that ships, trained on every training source.
def one_net(s): m=torchvision.models.resnet18(); m.fc=torch.nn.Sequential(torch.nn.Dropout(.3),torch.nn.Linear(512,9)); m.load_state_dict(torch.load(f"gate3/b/R_{s}.pt",map_location="cpu")); return m
class Net(torch.nn.Module):
    def __init__(z): super().__init__(); z.m=torch.nn.ModuleList([one_net(s) for s in SEED])
    def forward(z,x): return sum(torch.softmax(m(x),1) for m in z.m)/len(z.m)
t=round(cut(run("none")),4); torch.onnx.export(Net().eval(),torch.rand(1,3,224,224),"gate3/organ_gate.onnx",input_names=["image"],output_names=["probs"],opset_version=17,dynamo=False); onnx.save(c16(onnx.load("gate3/organ_gate.onnx"),keep_io_types=True),"gate3/organ_gate.onnx")
P=on("gate3/organ_gate.onnx",("karim2","smc","lus2"))
gap=max(abs(P[n]-avg(run("none"),n)).max() for n in P); assert gap<.05,gap; y=Z["y_karim2"]; q=P["karim2"]; o=old["karim2"]
pel=lambda v:np.where(v==6,4,v); conf=np.zeros((8,9),int); np.add.at(conf,(y,q.argmax(1)),1)
rad=lambda p,a:dict(right_organ=f(p.argmax(1)==y),right_organ_with_ovary_and_pelvis_as_one=f(pel(p.argmax(1))==pel(y)),recall={c:f(p.argmax(1)[y==i]==i) for i,c in enumerate(CLS[:8])},liver_accepted=f(a[y==3]),other_organ_let_through=f(a[y!=3]))
final={"second radiologist, Bangladesh, 963 images, text removed":{"3.2.0 and earlier":rad(o,prev(o)),"now":rad(q,new(q,t))},"South Korea, 500 liver images, liver accepted":{"3.2.0 and earlier":f(prev(old["smc"])),"now":f(new(P["smc"],t))},"China, LUS-7Seg, 500 images of other people, liver accepted":{"3.2.0 and earlier":f(prev(old["lus2"])),"now":f(new(P["lus2"],t))}}
out=dict(classes=CLS,liver_cut=t,rule="Liver if the liver score is at least liver_cut. Otherwise the top group, or unsure",cut="mean of the three models' own cut-offs. Each keeps 99.5% of other-organ images in a 15% slice of its training sources below it",never_trained_on=final,confusion_rows_true_second_radiologist=conf.tolist(),left_out=held,**{"kidney let through, both FOCUS-7D collections left out":kidney})
json.dump(out,open("gate3/organ_gate.json","w"),indent=1); print(json.dumps(out,indent=0)); print("onnx gap",gap)
