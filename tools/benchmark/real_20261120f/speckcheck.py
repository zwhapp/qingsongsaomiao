import cv2, numpy as np, sys

def load_bw(path):
    img = cv2.imread(path, 0)
    u = set(np.unique(img).tolist())
    if not u <= {0,255}:
        _, img = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY)
    return img  # 0=ink? no: our out.png has ink=black(0)? check later

def analyze(path, topfrac=0.12):
    binimg = load_bw(path)  # assume black text on white (standard)
    h,w = binimg.shape
    ink = (binimg==0).astype(np.uint8)*255  # ink = black pixels
    limit=int(np.ceil(h*topfrac)); band=ink[:limit]
    rowink=(band>0).sum(1)
    ncc,_,stats,_=cv2.connectedComponentsWithStats((band>0).astype(np.uint8),8)
    specks=[]; texts=[]
    for i in range(1,ncc):
        x,y,ww,hh,area=stats[i]
        if hh<=6 and ww>=40: specks.append((x,y,ww,hh,area))
        elif area>=50: texts.append((x,y,ww,hh,area))
    print(f"{path}: {w}x{h} inkRows={int((rowink>0).sum())}/{limit}; flatWideCCs(h<=6,w>=40)={len(specks)}; textishCCs={len(texts)}")
    return specks, texts

for f in sys.argv[1:]:
    analyze(f)
