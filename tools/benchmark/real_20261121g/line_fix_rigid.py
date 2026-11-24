"""
刚体旋转法矫正目标行: 整行作为一个刚体旋转到水平(字形不变形),
而不是逐列位移场(会压扁字)。在拼图上演示并与用户连线对比。
"""
import cv2, numpy as np

im = cv2.imread('C:/Users/zwhco/Desktop/image.jpeg')
g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
h, w = g.shape
APP_LINE_Y = 1029
THETA = 3.47   # APP目标行倾角(左低右高, 需逆时针转3.47°拉平)

# ---- 局部刚体旋转: 以目标行为中心, 带内整块旋转, 带外权重过渡 ----
# 用逐像素反向映射: 对每个输出像素(y,x), 求它在该行局部坐标下旋转前的源位置
gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
cy = APP_LINE_Y - 18          # 旋转中心(目标行中心)
cx = w/2.0
# 局部权重: 以目标行中心为轴, 半径R内全额旋转, 之外线性衰减到0(不影响相邻行)
R = 26.0; FADE = 16.0
dabs = np.abs(gy - cy)
wgt = np.clip((R + FADE - dabs)/FADE, 0, 1)
th = np.radians(-THETA) * wgt   # 有效旋转角(带内=-3.47°, 带外→0)
# 绕(cx,cy)旋转: 源坐标 = center + Rot(-th)*(p-center)
dx = gx - cx; dy = gy - cy
cos_t = np.cos(th); sin_t = np.sin(th)
sx = cx + cos_t*dx + sin_t*dy
sy = cy - sin_t*dx + cos_t*dy
mx = sx.astype(np.float32); my = sy.astype(np.float32)
fixed = cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

# ---- 验证: 连线之上字顶轮廓角 ----
def top_prof(gray,y0,y1):
    p=[]
    for x in range(gray.shape[1]):
        idx=np.where(gray[y0:y1,x]<80)[0]
        p.append(y0+idx[0] if len(idx) else np.nan)
    return np.array(p)
def metrics(p):
    v=~np.isnan(p); xs=np.arange(len(p))[v]; ys=p[v]
    ang=np.degrees(np.arctan(np.polyfit(xs,ys,1)[0]))
    return ang
b=metrics(top_prof(g,995,1029)); a=metrics(top_prof(fixed,995,1029))
print('刚体旋转: BEFORE %+.2f° -> AFTER %+.2f°'%(b,a))

# ---- 拼图 ----
y0,y1=990,1062
b1=im[y0:y1,:].copy()
b2=cv2.cvtColor(fixed[y0:y1,:],cv2.COLOR_GRAY2BGR)
sc=2
b1=cv2.resize(b1,(w*sc,(y1-y0)*sc),interpolation=cv2.INTER_CUBIC)
b2=cv2.resize(b2,(w*sc,(y1-y0)*sc),interpolation=cv2.INTER_CUBIC)
yy=int((APP_LINE_Y-y0)*sc)
cv2.line(b1,(0,yy),(w*sc,yy),(0,0,255),2)
cv2.line(b2,(0,yy),(w*sc,yy),(0,200,0),2)
cv2.putText(b1,'BEFORE %+.2f deg'%b,(10,26),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,0,255),2)
cv2.putText(b2,'AFTER %+.2f deg'%a,(10,26),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,150,0),2)
cv2.imwrite('line_fix_rigid_ab.png',np.vstack([b1,b2]))
print('wrote line_fix_rigid_ab.png')
