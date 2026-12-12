"""验证 TFLite u2netp(fp32/fp16) 与 ONNX fp32 的分割一致性 + 铺平 OCR.
为"零新增 runtime 进包"做评估. 纯离线诊断.
用法: py tflite_verify.py
"""
import sys, os, cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from ocr_util import ocr_chars
from u2net_paper_seg import normalize as prep
from u2net_coons import coons_map
import tensorflow as tf
import onnxruntime as ort

ML = os.path.join(HERE, '..', 'ml_models')
MODELS_TF = {
    'tf_fp32': os.path.join(ML, 'tfout', 'u2netp_float32.tflite'),
    'tf_fp16': os.path.join(ML, 'tfout', 'u2netp_float16.tflite'),
}

def onnx_mask(img, sess):
    h, w = img.shape[:2]
    o = sess.run(None, {sess.get_inputs()[0].name: prep(img)})[0][0, 0]
    o = (o - o.min()) / (o.max() - o.min() + 1e-8)
    return cv2.resize(o, (w, h)) > 0.5

def tf_mask(img, path):
    h, w = img.shape[:2]
    interp = tf.lite.Interpreter(model_path=path, num_threads=4)
    try:
        interp.allocate_tensors()
    except RuntimeError as e:
        print('  [skip %s: CPU 不支持 fp16 conv]' % os.path.basename(path))
        return None
    ind = interp.get_input_details()[0]
    outd = interp.get_output_details()[0]
    x = prep(img).astype(np.float32)          # NCHW 1,3,320,320
    x = x.transpose(0, 2, 3, 1)                # -> NHWC 1,320,320,3
    x = x.astype(ind['dtype'])
    interp.set_tensor(ind['index'], x)
    interp.invoke()
    o = interp.get_tensor(outd['index'])[0, :, :, 0]
    o = (o - o.min()) / (o.max() - o.min() + 1e-8)
    return cv2.resize(o, (w, h)) > 0.5

def coons_ocr(img, m):
    mk = m.astype(np.uint8) * 255
    mx, my = coons_map(mk)
    f = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    mw = cv2.remap(mk, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    f[mw < 127] = 255
    return ocr_chars(f)

def main():
    sess = ort.InferenceSession(os.path.join(ML, 'u2netp.onnx'), providers=['CPUExecutionProvider'])
    samples = ['incoming/batch_bent_book_01', 'incoming/batch_bent_book_02', 'incoming/batch_bent_book_03']
    print('%-18s | %-22s | %-16s | %-16s' % ('sample', 'ONNX fp32 (4.4MB)', 'TF fp32 (4.36MB)', 'TF fp16 (2.21MB)'))
    print('%-18s | %-22s | %-16s | %-16s' % ('', 'IoU  OCR', 'IoU  OCR', 'IoU  OCR'))
    print('-' * 84)
    for d in samples:
        img = cv2.imread(os.path.join(d, 'orig.jpg'))
        m_onnx = onnx_mask(img, sess)
        ocr_onnx = coons_ocr(img, m_onnx)
        cells = ['     %d' % ocr_onnx]
        for k, p in MODELS_TF.items():
            mt = tf_mask(img, p)
            if mt is None:
                cells.append('  n/a')
                continue
            iou = ((m_onnx & mt).sum()) / ((m_onnx | mt).sum())
            cells.append('%.3f %d' % (iou, coons_ocr(img, mt)))
        print('%-18s | %-22s | %-16s | %-16s' % (os.path.basename(d), cells[0], cells[1], cells[2]))
    print('-' * 84)
    print('ONNX fp32 参照: b01=344 b02=540 b03=508 (WPS: 352/536/507)')

if __name__ == '__main__':
    main()
