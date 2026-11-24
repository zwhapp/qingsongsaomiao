#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""自研轻量展平流场模型训练 (TensorFlow/Keras, 与 train_hand.py 同风格)。

I/O 契约（对应将要写的 DewarpFlow.kt）:
  输入  [1,256,256,3] float32 RGB 0..1
  输出  [1,256,256,2] float32, tanh -> [-1,1] 修正流场
        ch0=map_x偏移, ch1=map_y偏移
  端侧 remap: sample = src(x + fx*(W-1)/2, y + fy*(H-1)/2)

模型: 单卷积/层 U-Net(16/32/64/128), ~0.26M 参数, 量化后 ~0.3MB。
损失: L1(flow) + λ_flat·平图零场约束 + λ_smooth·场平滑
  ★ 平图约束是 DewarpNet 失败教训的核心: 输入平整时输出必须≈0。
    数据里 30% 是平图(标签全零), 这里对它们的输出额外加权惩罚。

用法: python tools/train/train_dewarp.py --epochs 30 --batch 16
"""
import argparse
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "dewarp")
OUT = os.path.join(HERE, "out_dewarp")
SIZE = 256


def load_pairs(batch, data_dir=DATA):
    imgs = sorted(f for f in os.listdir(os.path.join(data_dir, "images")) if f.endswith(".png"))
    paths = [(os.path.join(data_dir, "images", f), os.path.join(data_dir, "flows", f)) for f in imgs]
    rng = np.random.default_rng(11)
    perm = rng.permutation(len(paths))
    n_val = max(int(len(paths) * 0.08), 50)
    val = set(perm[:n_val].tolist())
    tr = [paths[i] for i in range(len(paths)) if i not in val]
    va = [paths[i] for i in sorted(val)]

    def gen(pairs, augment):
        def _g():
            for ip, fp in pairs:
                im = cv2.imread(ip, cv2.IMREAD_COLOR)
                im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                fl = cv2.imread(fp, cv2.IMREAD_UNCHANGED).astype(np.float32)
                fx = fl[:, :, 0].astype(np.float32) / 65535.0 * 2.0 - 1.0
                fy = fl[:, :, 1].astype(np.float32) / 65535.0 * 2.0 - 1.0
                flow = np.stack([fx, fy], axis=-1)
                if augment:
                    # 左右翻转: x 与 fx 同时反号
                    if rng.random() < 0.5:
                        im = im[:, ::-1, :].copy()
                        flow = flow[:, ::-1, :].copy()
                        flow[:, :, 0] *= -1
                    # 明暗扰动(不改flow)
                    im = np.clip(im * rng.uniform(0.8, 1.2), 0, 1)
                yield im, flow
        return _g

    signature = (tf.TensorSpec((SIZE, SIZE, 3), tf.float32),
                 tf.TensorSpec((SIZE, SIZE, 2), tf.float32))
    ds_tr = tf.data.Dataset.from_generator(gen(tr, True), output_signature=signature)
    ds_tr = ds_tr.shuffle(256).batch(batch).prefetch(tf.data.AUTOTUNE)
    ds_va = tf.data.Dataset.from_generator(gen(va, False), output_signature=signature)
    ds_va = ds_va.batch(batch).prefetch(tf.data.AUTOTUNE)
    return ds_tr, ds_va, len(tr), len(va)


def conv_block(x, ch):
    x = layers.Conv2D(ch, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x


def build_model():
    inp = layers.Input((SIZE, SIZE, 3))
    c1 = conv_block(inp, 16)
    p1 = layers.MaxPooling2D()(c1)
    c2 = conv_block(p1, 32)
    p2 = layers.MaxPooling2D()(c2)
    c3 = conv_block(p2, 64)
    p3 = layers.MaxPooling2D()(c3)
    c4 = conv_block(p3, 128)
    u3 = layers.UpSampling2D(size=2, interpolation="bilinear")(c4)
    d3 = conv_block(layers.Concatenate()([u3, c3]), 64)
    u2 = layers.UpSampling2D(size=2, interpolation="bilinear")(d3)
    d2 = conv_block(layers.Concatenate()([u2, c2]), 32)
    u1 = layers.UpSampling2D(size=2, interpolation="bilinear")(d2)
    d1 = conv_block(layers.Concatenate()([u1, c1]), 16)
    out = layers.Conv2D(2, 1, activation="tanh")(d1)
    return models.Model(inp, out, name="dewarp_flow_unet")


def loss_fn(y_true, y_pred):
    # ★ v3 修复: v2 塌缩根因是 flat 样本占~51%且 flat_pen 权重 3.0,
    #   val_loss 被平图主导, checkpoint 选了"无脑输出零"的塌缩模型。
    #   现在: 弯曲样本 l1 加权 3x 主导梯度, flat_pen 降到 0.5 只保底。
    diff = tf.abs(y_true - y_pred)
    is_flat = tf.reduce_all(tf.abs(y_true) < 0.001, axis=[1, 2, 3])
    flat_w = tf.cast(is_flat, tf.float32)        # [B] 1=平图
    curve_w = 1.0 - flat_w                       # [B] 1=弯曲
    per_l1 = tf.reduce_mean(diff, axis=[1, 2, 3])  # [B]
    l1 = tf.reduce_mean((3.0 * curve_w + flat_w) * per_l1)
    # 平图零场约束(保底, 不再主导)
    flat_pen = tf.reduce_mean(tf.abs(y_pred), axis=[1, 2, 3])  # [B]
    flat_pen = tf.reduce_mean(flat_w * flat_pen)
    # 场平滑(二阶差分近似)
    dx = y_pred[:, :, 1:, :] - y_pred[:, :, :-1, :]
    dy = y_pred[:, 1:, :, :] - y_pred[:, :-1, :, :]
    smooth = tf.reduce_mean(tf.abs(dx)) + tf.reduce_mean(tf.abs(dy))
    return l1 + 0.5 * flat_pen + 0.1 * smooth


def flat_mae(y_true, y_pred):
    is_flat = tf.reduce_all(tf.abs(y_true) < 0.001, axis=[1, 2, 3])
    w = tf.cast(is_flat, tf.float32)
    mae = tf.reduce_sum(tf.abs(y_pred), axis=[1, 2, 3]) / (SIZE * SIZE * 2)
    n = tf.reduce_sum(w) + 1e-6
    return tf.reduce_sum(w * mae) / n


def curve_mae(y_true, y_pred):
    """只看弯曲样本的 l1 —— 用它当 checkpoint 指标, 避免选中零场塌缩模型。"""
    is_flat = tf.reduce_all(tf.abs(y_true) < 0.001, axis=[1, 2, 3])
    w = 1.0 - tf.cast(is_flat, tf.float32)
    mae = tf.reduce_mean(tf.abs(y_true - y_pred), axis=[1, 2, 3])
    return tf.reduce_sum(w * mae) / (tf.reduce_sum(w) + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    ds_tr, ds_va, ntr, nva = load_pairs(args.batch, args.data)
    print("train", ntr, "val", nva)
    model = build_model()
    model.summary()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss_fn,
                  metrics=[flat_mae, curve_mae])
    os.makedirs(args.out, exist_ok=True)
    # ★ v3: 监控 val_curve_mae(弯曲恢复能力), 不再用被平图主导的 val_loss。
    cb = [
        tf.keras.callbacks.ModelCheckpoint(os.path.join(args.out, "best.keras"),
            save_best_only=True, monitor="val_curve_mae", mode="min", verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_curve_mae", mode="min", factor=0.5, patience=4, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_curve_mae", mode="min", patience=12, restore_best_weights=True),
    ]
    model.fit(ds_tr, validation_data=ds_va, epochs=args.epochs, callbacks=cb)
    print("saved", os.path.join(args.out, "best.keras"))


if __name__ == "__main__":
    main()
