#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 best.keras 导出为量化 TFLite (与 export_hand.py 同风格)。"""
import os
import sys
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "out_dewarp"
    outdir = outdir if os.path.isabs(outdir) else os.path.join(HERE, outdir)
    src = os.path.join(outdir, "best.keras")
    dst = os.path.join(outdir, "dewarp_flow.tflite")
    model = tf.keras.models.load_model(src, compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite = converter.convert()
    with open(dst, "wb") as f:
        f.write(tflite)
    print("wrote", dst, len(tflite) / 1024, "KB")


if __name__ == "__main__":
    main()
