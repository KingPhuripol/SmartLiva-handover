"""Fibrosis risk from blood results and body size (3.11.0). It never looks at the image.

    python fibrosis_blood.py FOLDER

Downloads NHANES (US public health survey, public domain) into FOLDER, fits on 2017 to March
2020 and scores once on August 2021 to August 2023. The label is liver stiffness by FibroScan
at the cut-offs of Eddowes 2019 (450 biopsied people): 8.2, 9.7 and 13.6 kPa for F2, F3, F4.
People with hepatitis B (surface antigen) are left out: too few to learn from, so the app gives them no answer.
Shares are of the people in the sample, without the survey weights, so they are not shares of the US population.
The test years were scored twice: the first run read the antibody column as infection by mistake.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT, DIR = Path(__file__).resolve().parents[1], Path(sys.argv[1])
CUTS = {"F2": 8.2, "F3": 9.7, "F4": 13.6}
COLUMNS = {
    "LUX": ["LUAXSTAT", "LUXSMED"], "DEMO": ["RIAGENDR", "RIDAGEYR", "RIDRETH3"], "BMX": ["BMXBMI"], "DIQ": ["DIQ010"],
    "BIOPRO": ["LBXSASSI", "LBXSATSI", "LBXSAPSI", "LBXSGTSI", "LBXSAL"], "CBC": ["LBXPLTSI"], "HEPBD": ["LBDHBG"], "HEPC": ["LBXHCR"],
}
LOGS = {"ast": "LBXSASSI", "alt": "LBXSATSI", "platelets": "LBXPLTSI", "alp": "LBXSAPSI", "bmi": "BMXBMI", "ggt": "LBXSGTSI"}


def load(year):
    d = None
    for name, cols in COLUMNS.items():
        file = f"P_{name}.xpt" if year == 2017 else f"{name}_L.xpt"
        if not (DIR / file).exists():
            urllib.request.urlretrieve(f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{file}", DIR / file)
        t = pd.read_sas(DIR / file)[["SEQN", *cols]]
        d = t if d is None else d.merge(t, how="left", on="SEQN")
    d = d[(d.LUAXSTAT == 1) & d.LUXSMED.notna() & (d.RIDAGEYR >= 18)]
    x = pd.DataFrame({"age": d.RIDAGEYR, "male": (d.RIAGENDR == 1) * 1.0, "albumin": d.LBXSAL, "diabetes": (d.DIQ010 == 1) * 1.0,
                      "hcv_positive": (d.LBXHCR == 1) * 1.0, **{k: np.log(d[c]) for k, c in LOGS.items()}})
    keep = x[["ast", "alt", "platelets", "bmi"]].notna().all(axis=1) & (d.LBDHBG != 1)  # the app asks for these, so they are never guessed
    return x[keep].reset_index(drop=True), d.LUXSMED[keep].reset_index(drop=True), (d.RIDRETH3 == 6)[keep].values


if __name__ == "__main__":
    DIR.mkdir(parents=True, exist_ok=True)
    (x, kpa, _), (xt, kt, asian) = load(2017), load(2021)
    median, low, high = x.median(), x.quantile(0.005), x.quantile(0.995)
    clean = lambda v: v.fillna(median).clip(low, high, axis=1)
    X, T = clean(x), clean(xt)
    bare = T.assign(alp=median.alp, ggt=median.ggt, albumin=median.albumin)  # only the required fields
    # The log of FIB-4 (the blood fields are logs already), which gives the same AUROC.
    fib4 = np.log(xt.age) + xt.ast - xt.platelets - xt.alt / 2
    fit = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
    model = {"fields": list(X), "median": median.round(4).to_dict(), "min": low.round(4).to_dict(), "max": high.round(4).to_dict(), "stages": {}}
    result = {"train": {"years": "2017 to March 2020", "people": len(x)}, "test": {"years": "August 2021 to August 2023", "people": len(xt), "Asian American": int(asian.sum())}, "stages": {}}
    scores = {}
    for stage, cut in CUTS.items():
        y, yt = kpa >= cut, kt >= cut
        cv = cross_val_predict(fit(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        m = fit().fit(X, y)
        w = m[1].coef_[0] / m[0].scale_
        p = m.predict_proba(T)[:, 1]
        scores[stage] = (yt.values, p)
        lo, hi = np.quantile(cv[y], 0.1), np.quantile(cv[~y], 0.9)
        model["stages"][stage] = {"intercept": round(float(m[1].intercept_[0] - w @ m[0].mean_), 5), "weights": {k: round(float(v), 5) for k, v in zip(X, w)}, "low": round(float(lo), 4), "high": round(float(hi), 4)}
        result["stages"][stage] = {
            "kPa": cut, "people at or above": int(yt.sum()), "AUROC, 5 folds of the training years": round(auc(y, cv), 3), "AUROC": round(auc(yt, p), 3),
            "AUROC without ALP, GGT and albumin": round(auc(yt, m.predict_proba(bare)[:, 1]), 3), "AUROC of BMI alone": round(auc(yt, T.bmi), 3), "AUROC of FIB-4": round(auc(yt, fib4), 3),
            "AUROC, Asian American": f"{auc(yt[asian], p[asian]):.3f} with {int(yt[asian].sum())} people at or above",
            "low group": {"share": round(float((p < lo).mean()), 3), "at or above": round(float(yt[p < lo].mean()), 4)},
            "high group": {"share": round(float((p >= hi).mean()), 3), "at or above": round(float(yt[p >= hi].mean()), 3), "sensitivity": round(float((p[yt] >= hi).mean()), 3), "specificity": round(float((p[~yt] < hi).mean()), 3)},
            "mean predicted and real share": [round(float(p.mean()), 3), round(float(yt.mean()), 3)],
        }
    p, yt = scores["F3"][1], scores["F3"][0]
    s3 = model["stages"]["F3"]
    groups = {"low": p < s3["low"], "intermediate": (p >= s3["low"]) & (p < s3["high"]), "high": p >= s3["high"]}
    result["groups shown in the app, from F3"] = {g: {"share": round(float(m.mean()), 3), **{f"{c} kPa or more": round(float((kt[m] >= c).mean()), 3) for c in CUTS.values()}} for g, m in groups.items()}
    thin = (np.exp(xt.bmi) < 25).values
    result["BMI under 25"] = {"people": int(thin.sum()), "9.7 kPa or more": int(yt[thin].sum()), "of these in the low group": int((yt & thin & groups["low"]).sum()), "AUROC F3": round(auc(yt[thin], p[thin]), 3)}
    rng, draws = np.random.default_rng(0), []
    for _ in range(1000):
        i = rng.integers(0, len(kt), len(kt))
        draws.append([auc(y[i], p[i]) for y, p in scores.values()] + [np.mean([auc(y[i], p[i]) - auc(y[i], fib4.values[i]) for y, p in scores.values()])])
    q = np.quantile(draws, [0.025, 0.975], axis=0).round(3).T.tolist()
    for stage, ci in zip(CUTS, q):
        result["stages"][stage]["95% interval"] = ci
    result["mean gain over FIB-4, 95% interval"] = q[3]
    guess = np.exp(make_pipeline(StandardScaler(), Ridge(10)).fit(X, np.log(kpa)).predict(T))
    result["stiffness in kPa, not used"] = {"mean absolute error": round(float(abs(guess - kt).mean()), 2), "always the median": round(float(abs(kpa.median() - kt).mean()), 2), "error in people at 8.2 or more": round(float(abs(guess - kt)[kt >= 8.2].mean()), 2)}
    groups = result["groups shown in the app, from F3"]
    model = {k: v for k, v in model.items() if k != "stages"} | s3 | {"share_at_9.7_kPa": {g: v["9.7 kPa or more"] for g, v in groups.items()}}
    (ROOT / "backend/src/workflow/specialists/fibrosis_model.json").write_text(json.dumps(model, indent=1) + "\n")
    (ROOT / "results/fibrosis_blood.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
