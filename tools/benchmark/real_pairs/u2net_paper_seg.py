"""U2Net 显著性分割, 看能否给出弯页纸面 mask / 纸缘弧线.
纯离线诊断, 不改 app. 用默认 Python(ORT CPU).
"""
import sys, os, cv2, numpy as np, onnxruntime as ort

MODEL = os.path.join(os.path.dirname(__file__), '..', 'ml_models', 'u2net.onnx')
IN = 320

def normalize(img):
    # rembg u2net 预处理: resize 320, /255, 减均值除标准差
    x = cv2.resize(img, (IN, IN), interpolation=cv2.INTER_LINEAR)
    x = x.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    x = (x - mean) / std
    return x.transpose(2, 0, 1)[None].astype(np.float32)

def infer(img, sess):
    h, w = img.shape[:2]
    x = normalize(img)
    iname = sess.get_inputs()[0].name
    out = sess.run(None, {iname: x})[0]
    m = out[0, 0]
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    return m

def main():
    sess = ort.InferenceSession(MODEL, providers=['CPUExecutionProvider'])
    print('inputs', [(i.name, i.shape) for i in sess.get_inputs()])
    print('outputs', [(o.name, o.shape) for o in sess.get_outputs()])
    for d in sys.argv[1:] or ['incoming/batch_bent_book_03', 'incoming/batch_bent_book_02', 'incoming/batch_bent_book_01']:
        p = os.path.join(d, 'orig.jpg')
        img = cv2.imread(p)
        if img is None:
            print('skip', p); continue
        m = infer(img, sess)
        mask = (m > 0.5).astype(np.uint8) * 255
        tag = os.path.basename(d.rstrip('/\\'))
        cv2.imwrite('/tmp/%s_u2net_mask.jpg' % tag, mask)
        # 叠加显示
        ov = img.copy()
        edge = cv2.Canny(mask, 50, 150)
        ov[edge > 0] = (0, 0, 255)
        s = 900 / img.shape[0]
        cv2.imwrite('/tmp/%s_u2net_overlay.jpg' % tag, cv2.resize(ov, None, fx=s, fy=s))
        print('%s mask前景占比=%.3f saved' % (tag, float((mask > 0).mean())))

if __name__ == '__main__':
    main()
