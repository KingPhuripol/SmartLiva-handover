"""lesion_train.py <set> [seed]. Sets: A0-A4, B0-B4 (folds), Aall, Ball, Call, Dall (every image)."""
import sys
from rfdetr import RFDETRSmall
k=sys.argv[1]; s=int(sys.argv[2]) if len(sys.argv)>2 else 0; O="lesion/"; E=40 if k[0]=="A" else 20
RFDETRSmall(num_classes=2).train(dataset_dir=O+k,epochs=E,batch_size=16,grad_accum_steps=1,lr=1e-4,lr_encoder=1.5e-4,lr_scheduler="cosine",warmup_epochs=1.0,num_workers=8,output_dir=O+"runs/"+k+(f"_s{s}" if s else ""),tensorboard=False,run_test=False,seed=s)
