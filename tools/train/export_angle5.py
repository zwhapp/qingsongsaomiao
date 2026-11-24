#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""导出 angle5 角度表网络为 TFLite（float32 + int8 两版，均无 Lambda 层）。"""
import os, numpy as np, tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "out_angle5", "best.keras")
tf.keras.config.enable_unsafe_deserialization()
model = tf.keras.models.load_model(SRC, compile=False)
print("model loaded, params:", model.count_params())

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tfl = converter.convert()
out = os.path.join(HERE, "out_angle5", "angle_table.tflite")
open(out, "wb").write(tfl)
print("wrote", out, len(tfl) // 1024, "KB")

# 冒烟：加载+推理
interp = tf.lite.Interpreter(model_path=out)
interp.allocate_tensors()
I = interp.get_input_details()[0]["index"]
O = interp.get_output_details()[0]["index"]
x = np.random.rand(1, 256, 256, 1).astype(np.float32)
interp.set_tensor(I, x); interp.invoke()
y = interp.get_tensor(O)
print("output shape", y.shape, "range", float(y.min()), float(y.max()))
