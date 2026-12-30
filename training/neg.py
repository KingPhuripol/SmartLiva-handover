"""600 healthy LUS-7Seg images from the outline model's training patients, one per patient."""
import glob,json,os,numpy as np
s=json.load(open("outline_split.json"))["train_patients"]; r=np.random.default_rng(0); R=os.environ["SMARTLIVA_DATA"]+"/LUS-7Seg/"
json.dump([str(r.choice(sorted(glob.glob(R+p+"/*/*.jpg")))) for p in r.choice(s,600,replace=False)],open("lus_neg.json","w"))
