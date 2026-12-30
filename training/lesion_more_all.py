"""Tried and not used (3.12.0): the models of lesion_more.py trained on every image and exported.  lesion_more_all.py data | train ARM | export ARM"""
import json,os,sys,glob,shutil
a=sys.argv[:]
sys.argv=sys.argv[:1]; import lesion_more
def data():
    d="lesion/Sall"; os.makedirs(d+"/train",exist_ok=True); J=None; n=m=0
    for p in("train","valid"):
        j=json.load(open(f"lesion/S0/{p}/_annotations.coco.json")); mp={}
        if J is None: J=dict(j,images=[],annotations=[])
        for i in j["images"]:
            mp[i["id"]]=n; J["images"].append(dict(i,id=n,file_name=p+"_"+i["file_name"])); n+=1; t=f"{d}/train/{p}_{i['file_name']}"
            if not os.path.lexists(t): os.symlink(os.path.abspath(f"lesion/S0/{p}/{i['file_name']}"),t)
        for q in j["annotations"]: J["annotations"].append(dict(q,id=m,image_id=mp[q["image_id"]])); m+=1
    names=[i["file_name"] for i in J["images"]]; assert len(set(names))==len(names)
    json.dump(J,open(d+"/train/_annotations.coco.json","w"))
    if not os.path.lexists(d+"/valid"): os.symlink(os.path.abspath("lesion/S0/valid"),d+"/valid")
    print(n,"images",m,"lesions; index has",len(lesion_more.L.C))
def train(arm):
    N=lesion_more.NET[arm[0]]; w=dict(pretrain_weights=f"lesion/runs/pre{arm[0]}/last_ema.pth") if arm.endswith("B") else {}
    N(num_classes=2,**w).train(dataset_dir="lesion/Sall",output_dir=f"lesion/runs/{arm}all",**lesion_more.TR)
def export(arm):
    N=lesion_more.NET[arm[0]]; d=f"lesion/onnx_last/{arm}"; shutil.rmtree(d,ignore_errors=True); os.makedirs(d); N(pretrain_weights=f"lesion/runs/{arm}all/last_ema.pth",num_classes=2).export(output_dir=d)
    from onnxruntime.quantization import quantize_dynamic,QuantType
    f=glob.glob(d+"/*.onnx")[0]; quantize_dynamic(f,d+"/int8.onnx",op_types_to_quantize=["MatMul","Gemm"],weight_type=QuantType.QInt8,per_channel=True)
    import onnxruntime as o; s=o.InferenceSession(d+"/int8.onnx",providers=["CPUExecutionProvider"]); print(arm,f,[(i.name,i.shape) for i in s.get_inputs()],[(i.name,i.shape) for i in s.get_outputs()],os.path.getsize(f)//2**20,os.path.getsize(d+"/int8.onnx")//2**20)
{"data":data,"train":lambda:train(a[2]),"export":lambda:export(a[2])}[a[1]]()
