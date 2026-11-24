#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断 angle5 网络：预测 vs 真值表，是否塌缩/相关。"""
import os, csv, cv2, numpy as np, tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "angle5")
rows = list(csv.DictReader(open(os.path.join(DATA, "manifest.csv"))))
tables = np.load(os.path.join(DATA, "tables.npy"))

import sys
model_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out_angle5_probe", "best.keras")
model = tf.keras.models.load_model(model_path, compile=False, safe_mode=False)

va = [i for i, r in enumerate(rows) if r["split"] == "val" and r["mode"] != "flat"]
X, Y = [], []
for i in va:
    p = os.path.join(DATA, rows[i]["split"], "images", "%06d.png" % int(rows[i]["idx"]))
    X.append(cv2.imread(p, 0).astype(np.float32) / 255.0)
    Y.append(tables[i])
X = np.stack(X)[..., None]; Y = np.stack(Y)
P = model.predict(X, verbose=0)

print("model:", model_path)
print("val curve samples:", len(va))
print("Y mean|t| = %.5f   P mean|t| = %.5f" % (np.abs(Y).mean(), np.abs(P).mean()))
print("zero-pred MAE  = %.5f" % np.abs(Y).mean())
print("net    MAE     = %.5f" % np.abs(Y - P).mean())
print("corr(Y,P) overall = %.3f" % np.corrcoef(Y.ravel(), P.ravel())[0, 1])
# 逐模式
for m in ["lower_mono", "keystone", "bowl", "gentle_curve"]:
    idx = [k for k, i in enumerate(va) if rows[i]["mode"] == m]
    if not idx: continue
    yy, pp = Y[idx], P[idx]
    print("  %-13s n=%3d  corr=%.3f  Ymean=%.4f Pmean=%.4f  MAE(net)=%.4f MAE(zero)=%.4f" % (
        m, len(idx), np.corrcoef(yy.ravel(), pp.ravel())[0, 1],
        np.abs(yy).mean(), np.abs(pp).mean(),
        np.abs(yy - pp).mean(), np.abs(yy).mean()))
