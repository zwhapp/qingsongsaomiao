# -*- coding: utf-8 -*-
"""用**进包的那个** u2netp_paper.tflite 导出全分辨率纸面 mask PNG.
供 jvmcheck --coons 跑 app 端 DewarpGeometry 真代码, 保证模型/输入一致.
"""
import os, re, sys, cv2, numpy as np, tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, '..', 'ml_models', 'tflite_final', 'u2netp_float32.tflite')
IN = 320
RES = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

def mask_of(img, it):
    h, w = img.shape[:2]
    x = cv2.resize(img, (IN, IN), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = (x - np.array(RES, np.float32)) / np.array(STD, np.float32)
    it.set_tensor(it.get_input_details()[0]['index'], x[None].astype(np.float32))
    it.invoke()
    o = it.get_tensor(it.get_output_details()[0]['index'])[0, :, :, 0]
    o = (o - o.min()) / (o.max() - o.min() + 1e-8)
    m = cv2.resize(o, (w, h), interpolation=cv2.INTER_LINEAR)
    return (m > 0.5).astype(np.uint8) * 255

def main():
    it = tf.lite.Interpreter(model_path=MODEL, num_threads=4)
    it.allocate_tensors()
    outdir = os.path.join(HERE, 'ml_dewarp_evidence', 'masks')
    os.makedirs(outdir, exist_ok=True)
    for d in sys.argv[1:]:
        if os.path.isdir(d):
            tag = os.path.basename(d.rstrip('/\\'))
            img = cv2.imread(os.path.join(d, 'orig.jpg'))
        else:
            tag = os.path.splitext(os.path.basename(d))[0]
            tag = re.sub(r'_orig$', '', tag)
            img = cv2.imread(d)
        if img is None:
            print('skip', d); continue
        m = mask_of(img, it)
        p = os.path.join(outdir, '%s_mask.png' % tag)
        cv2.imwrite(p, m)
        print('%-20s %dx%d fg=%.3f -> %s' % (tag, img.shape[1], img.shape[0], (m > 0).mean(), p))

if __name__ == '__main__':
    main()
