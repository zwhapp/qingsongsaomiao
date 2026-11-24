#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第5版：低维角度表网络训练。

输入  [B,256,256,1] 灰度（等比缩放+pad，保持斜率）
输出  [B,16] tanh × OUT_SCALE = tan(a(r)) 逐带斜率表

★ 与前四版 dense flow 的本质区别（针对 v1~v4 失败根因）：
  1. 输出 16 维而非 65536 维 → 无病态回归，网络只能学全局低频行倾斜。
  2. 真值是施加的已知角度表（非从图上反推，无口径污染）。
  3. 底图是真实 dwgray（非 PIL 渲染字）→ 输入域与端侧一致，避免域外崩坏。
  4. 平图零表硬约束 → identity-on-flat（DewarpNet 失败教训）。

Loss：弯曲样本 MSE×3 + 平图零表×1 + 相邻带平滑×0.1
Checkpoint 监控 val_curve_mae（只看弯曲样本），避免选中零表塌缩模型。
"""
import argparse
import os
import csv
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "angle5")
SIZE = 256
NBANDS = 16
OUT_SCALE = 0.12          # tanh 输出 × 此值，覆盖真值斜率 ±0.09


def load_data():
    rows = list(csv.DictReader(open(os.path.join(DATA, "manifest.csv"))))
    tables = np.load(os.path.join(DATA, "tables.npy"))
    tr = [i for i, r in enumerate(rows) if r["split"] == "train"]
    va = [i for i, r in enumerate(rows) if r["split"] == "val"]
    def load_img(i):
        p = os.path.join(DATA, rows[i]["split"], "images", "%06d.png" % int(rows[i]["idx"]))
        im = cv2.imread(p, 0).astype(np.float32) / 255.0
        return im
    Xtr = np.stack([load_img(i) for i in tr])[..., None]
    Ytr = tables[tr] / OUT_SCALE          # 归一化到 tanh 域 [-1,1]
    Xva = np.stack([load_img(i) for i in va])[..., None]
    Yva = tables[va] / OUT_SCALE
    return Xtr, Ytr, Xva, Yva


def build_model():
    inp = layers.Input((SIZE, SIZE, 1))
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(inp)
    x = layers.MaxPooling2D()(x)          # 128
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)          # 64
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)          # 32
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    # 直接输出 tanh[-1,1]；训练时把真值表除以 OUT_SCALE 归一化到同域，
    # 避免 Lambda 层（Keras3 反序列化坑）。
    out = layers.Dense(NBANDS, activation="tanh")(x)
    return models.Model(inp, out, name="angle_table_net")


def is_flat(Y):
    return tf.reduce_all(tf.abs(Y) < 1e-6, axis=1)


def loss_fn(y_true, y_pred):
    flat = is_flat(y_true)
    curve_w = tf.cast(tf.logical_not(flat), tf.float32)
    flat_w = tf.cast(flat, tf.float32)
    per_mse = tf.reduce_mean(tf.square(y_true - y_pred), axis=1)
    curve_loss = tf.reduce_mean(curve_w * per_mse) / (tf.reduce_mean(curve_w) + 1e-6)
    flat_loss = tf.reduce_mean(flat_w * tf.reduce_mean(tf.square(y_pred), axis=1)) / (tf.reduce_mean(flat_w) + 1e-6)
    # 平滑：相邻带斜率差
    smooth = tf.reduce_mean(tf.square(y_pred[:, 1:] - y_pred[:, :-1]))
    return 3.0 * curve_loss + 1.0 * flat_loss + 0.1 * smooth


def curve_mae(y_true, y_pred):
    curve_w = tf.cast(tf.logical_not(is_flat(y_true)), tf.float32)
    mae = tf.reduce_mean(tf.abs(y_true - y_pred), axis=1)
    return tf.reduce_sum(curve_w * mae) / (tf.reduce_sum(curve_w) + 1e-6)


def flat_abs(y_true, y_pred):
    flat_w = tf.cast(is_flat(y_true), tf.float32)
    mae = tf.reduce_mean(tf.abs(y_pred), axis=1)
    return tf.reduce_sum(flat_w * mae) / (tf.reduce_sum(flat_w) + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default=os.path.join(HERE, "out_angle5"))
    args = ap.parse_args()
    Xtr, Ytr, Xva, Yva = load_data()
    print("train", Xtr.shape, "val", Xva.shape)
    print("curve mae baseline (zero pred): %.5f" % float(
        curve_mae(tf.constant(Yva), tf.zeros_like(tf.constant(Yva))).numpy()))
    model = build_model()
    model.summary()
    model.compile(optimizer=tf.keras.optimizers.Adam(2e-3), loss=loss_fn,
                  metrics=[curve_mae, flat_abs])
    os.makedirs(args.out, exist_ok=True)
    cb = [
        tf.keras.callbacks.ModelCheckpoint(os.path.join(args.out, "best.keras"),
            save_best_only=True, monitor="val_curve_mae", mode="min", verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_curve_mae", mode="min",
            factor=0.5, patience=6, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_curve_mae", mode="min",
            patience=18, restore_best_weights=True),
    ]
    model.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=args.epochs,
              batch_size=args.batch, callbacks=cb, verbose=1)
    print("saved", os.path.join(args.out, "best.keras"))


if __name__ == "__main__":
    main()
