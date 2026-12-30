"""Same tables as training/gate_test.py for one recipe, without the export. gate_crop_score.py R|C|CM"""
import sys,numpy as np
SEED=(0,1,2);Q=.995
LIV={"Poland":"byra","China FOCUS":"fliv","China Zenodo":"zenodo","USA":"tcia","China US-Liver":"usl"}
KIND={"heart":"fcarA+fcarB","fetus":"ffetA+ffetB+ffp","thyroid":"fthy","breast":"fbre+bbra","appendix":"fapp","carotid":"imt"}
SRC={"heart1":"fcarA","heart2":"fcarB","fetal F7D":"ffetA+ffetB","fetus ES":"ffp","kidney1":"fkid","kidney2":"fkid2","breast F7D":"fbre","breast BR":"bbra"}
Z=np.load("gate3/d.npz"); y=Z["y_karim2"]
for rec in sys.argv[1:]:
    run=lambda h:[np.load(f"gate3/b/{rec}_{h}_{s}.npz") for s in SEED]; cut=lambda R:np.mean([np.quantile(d["cal_p"][d["cal_y"]!=3,3],Q) for d in R]); avg=lambda R,n:np.mean([d["p_"+n] for d in R],0)
    def T(t): return {k:float(np.mean([(avg(run(h),n)[:,3]>=cut(run(h))).mean() for n in h.split("+")])) for k,h in t.items()}
    print("==",rec)
    for nm,t in(("livers accepted",LIV),("kind never seen",KIND),("kind seen, other source",SRC)): r=T(t); print(nm,round(np.mean(list(r.values())),3),{k:round(v,3) for k,v in r.items()})
    R=run("none"); c=cut(R); p=avg(R,"karim2"); a=p[:,3]>=c
    print("cut",round(c,3),"Korea",round((avg(R,"smc")[:,3]>=c).mean(),3),"LUS test",round((avg(R,"lus2")[:,3]>=c).mean(),3),"radiologist2 liver",round(a[y==3].mean(),3),"others through",round(a[y!=3].mean(),3),"right organ",round((p.argmax(1)==y).mean(),3))
