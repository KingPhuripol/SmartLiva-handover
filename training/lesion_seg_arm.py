"""Tried and not used: RF-DETR-Seg-S in place of the lesion model. python lesion_seg_arm.py K (0-4), then lesion_mask.py score seg"""
import json,os,sys,numpy as np; sys.argv,a=[sys.argv[0]],sys.argv; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import lesion_mask as L; from PIL import Image
k=int(a[1]); d=f"lesion/S{k}"
for p in("train","valid"):
    os.makedirs(f"{d}/{p}",exist_ok=True); j=json.load(open(f"lesion/B{k}/{p}/_annotations.coco.json")); src={i["id"]:i for i in j["images"]}
    for i in j["images"]:
        if not os.path.lexists(f"{d}/{p}/{i['file_name']}"): os.symlink(os.path.abspath(i["src"]),f"{d}/{p}/{i['file_name']}")
    for n in j["annotations"]: n["segmentation"]=[q.ravel().tolist() for q in L.poly(src[n["image_id"]]["src"])]
    json.dump(j,open(f"{d}/{p}/_annotations.coco.json","w"))
from rfdetr import RFDETRSegSmall
RFDETRSegSmall(num_classes=2).train(dataset_dir=d,epochs=20,batch_size=16,grad_accum_steps=1,lr=1e-4,lr_encoder=1.5e-4,lr_scheduler="cosine",warmup_epochs=1.0,num_workers=8,output_dir=f"lesion/runs/S{k}",tensorboard=False,run_test=False,seed=0)
m=RFDETRSegSmall(pretrain_weights=f"lesion/runs/S{k}/last_ema.pth",num_classes=2); out=[]
for i in np.where(L.FO==k)[0]:
    im=Image.open(L.FS[i]).convert("RGB"); r=m.predict(im,threshold=.001); t=L.mask(L.FS[i],(im.height,im.width)).astype(bool) if L.C[i]>=0 else None
    for q in np.argsort(-r.confidence)[:20]:
        iou=bi=0.
        if t is not None: u=r.mask[q]; iou=(u&t).sum()/max((u|t).sum(),1); ys,xs=np.where(t); w=[xs.min(),ys.min(),xs.max()+1,ys.max()+1]; p=r.xyxy[q]; ix=max(0,min(w[2],p[2])-max(w[0],p[0]))*max(0,min(w[3],p[3])-max(w[1],p[1])); bi=ix/((w[2]-w[0])*(w[3]-w[1])+(p[2]-p[0])*(p[3]-p[1])-ix)
        out.append((i,r.confidence[q],r.class_id[q],iou,bi))
np.save(f"lesion/seg_{k}.npy",np.array(out)); print("done",k,flush=True)
