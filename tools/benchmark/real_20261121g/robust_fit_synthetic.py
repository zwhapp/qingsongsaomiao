#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""合成测试：已知真值下注入标点/碎片型离群，量化四种拟合的鲁棒性。

选择依据的硬证据：控制变量，真值已知，重复 N 次取统计。
离群模型对标真实样本：
  - 标点型：y 方向 ±15~35px 的孤立点（引号/逗号被当字顶）
  - 碎片型：y 方向 +25~40px（字被切成上下两块，取到下半块）
真值：y = b*x + a + 小噪声(sigma=2px)，b 对应约 +0.5°。
"""
import numpy as np
from robust_fit_compare import ols, theil_sen, ransac_mad, tukey_irls

RNG = np.random.default_rng(20261123)
B_TRUE = np.tan(np.radians(0.5))   # 斜率 ~0.0087
A_TRUE = 100.0
N_IN = 22                           # 完整汉字数
OUT_TYPES = ['none', 'punct', 'frag', 'mixed']


def make_case(out_type, n_out):
    xs = np.sort(RNG.uniform(120, 1850, N_IN))
    ys = B_TRUE * xs + A_TRUE + RNG.normal(0, 2.0, N_IN)
    if out_type == 'none':
        return xs, ys, np.ones(N_IN, bool)
    # 注入离群：在随机 x 处把 y 拉偏
    idx = RNG.choice(N_IN, n_out, replace=False)
    ys = ys.copy()
    inl = np.ones(N_IN, bool)
    for k in idx:
        if out_type == 'punct':
            ys[k] += RNG.choice([-1, 1]) * RNG.uniform(15, 35)
        elif out_type == 'frag':
            ys[k] += RNG.uniform(25, 40)
        elif out_type == 'mixed':
            ys[k] += RNG.uniform(15, 40) * RNG.choice([-1, 1])
        inl[k] = False
    return xs, ys, inl


METHODS = [('OLS', ols), ('Theil', theil_sen),
           ('RANSAC', ransac_mad), ('IRLS', tukey_irls)]

print('真值斜率 b=%.5f (%.2f°), sigma=2px, 完整字 n=%d' %
      (B_TRUE, np.degrees(np.arctan(B_TRUE)), N_IN))
print('%-8s %-9s %10s %10s %9s %9s' %
      ('离群类型', '方法', '斜率误差', '角度误差°', '成功识别', 'rms真值'))
for out_type, n_out in [('none', 0), ('punct', 3), ('punct', 6),
                        ('frag', 4), ('mixed', 5), ('mixed', 8)]:
    print('-' * 60)
    print('离群=%s n_out=%d (污染 %.0f%%)' %
          (out_type, n_out, 100.0 * n_out / N_IN))
    for name, fn in METHODS:
        b_errs, a_errs, det, rms_true = [], [], [], []
        for _ in range(200):
            xs, ys, inl_true = make_case(out_type, n_out)
            c, r, inl = fn(xs, ys)
            b_errs.append(abs(c[0] - B_TRUE))
            a_errs.append(abs(np.degrees(np.arctan(c[0])) -
                              np.degrees(np.arctan(B_TRUE))))
            # 成功识别 = 预测 inlier 与真 inlier 的 IoU
            inter = (inl & inl_true).sum()
            union = (inl | inl_true).sum()
            det.append(inter / union if union else 1.0)
            rms_true.append(np.sqrt((r[inl_true] ** 2).mean()))
        print('  %-7s %10.5f %10.3f %9.2f %9.2f' %
              (name, np.median(b_errs), np.median(a_errs),
               np.median(det), np.median(rms_true)))
