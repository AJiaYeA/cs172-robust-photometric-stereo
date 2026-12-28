# 阶段二 · DiLiGenT 普通最小二乘基线

实现方法 A。10 个物体各用 96 盏灯，Ball 平均角误差 **4.2895°**，十物体等权平均 **15.4645°**。377,976 个前景像素全部有解，其中 377,903 个有有效真值，评测覆盖率 100%。

![Ball 的第 1 张输入、真值法向、LS 法向与角误差](../results/ls/ball/overview.png)

## 实现

- `scripts/prepare_data.py` 从 [DiLiGenT 官网](https://sites.google.com/site/photometricstereodata/single) 获取[单视角主包](https://drive.google.com/open?id=1EgC3x8daOWL4uQmc6c4nXVe4mdAMJVfg)。校验 SHA-256 后提取 `data/pmsData/` 的 1,030 个文件和 `data/estNormalNonLambert/` 的 10 份官方 L2 法向。后者只用于核验。原包 SHA-256 为 `d13f54e1bcd3da9cc19e2ececc5ad1a768784448a7fbb9d4428dc64f86c3e9f9`。
- `photometric/diligent.py` 按 `filenames.txt` 行号绑定照片、光向和 RGB 光强，再按灯号取子集。用 OpenCV 原位深解码，逐张确认全部 960 张均为 612 × 512 的 16 位三通道 PNG。BGR 转 RGB 后按通道计算 `(RGB / 65535) / 光强`，再取等权均值，保留超出 1 的亮度。Bear 保留前 20 帧。
- `photometric/ls.py` 对单位化光向和前景亮度矩阵用双精度 `numpy.linalg.lstsq` 批量求解，保留反照率缩放的法向 g、单位法向、秩、奇异值和条件数。秩不足 3、条件数超过 10⁶、非有限或长度不超过 10⁻¹² 的解标为无效。
- `photometric/metrics.py` 用前景与有效真值的交集固定评测范围。将预测和真值归一化，点积裁到 [−1, 1]，逐像素取反余弦转为度，再求物体均值。无解点不计作 0°。
- `scripts/run_ls.py` 输出[逐物体统计](../results/ls/metrics.csv)和 Ball 的[输入图](../results/ls/ball/input.png)、[真值](../results/ls/ball/truth.png)、[预测](../results/ls/ball/ls.png)、[误差图](../results/ls/ball/error.png)。四张图保留原坐标。`plots.py` 只在显示时对输入取 1/2.2 次幂，法向按 `(n+1)/2` 编码。误差图在 15° 封顶，统计保留 0–180°。

## 复现

按 [README](../README.md) 复跑。

1. 同向、垂直、反向的法向分别得到 0°、90°、180°。另测了无噪声线性模型、零向量、非有限观测、欠定和病态光向，以及 RGB 顺序和 16 位精度。
2. Ball 的画面中心 (306, 256) 和球心 (308, 264) 均朝向相机。相对球心向四边各取 50 像素，真值与预测的 x 分量均左负右正，y 分量均上正下负。球心单点重算与整图结果一致。
3. 逐行核对球心的 96 条查询记录，并在内存中交换清单行、模拟文件名重复。乱序选灯 44、46、14、83、18 时，第 44 盏仍对应 `044.png`，球心校正亮度为 0.1032267321。
4. 对照原包 `sampleCodeBaseline/L2_PMS.m` 和 `sampleCodeEvalNormal/mainNonLembert_boxPlot_perMethod.m`，用 Python 独立核验。采用原文件光向、MATLAB `rgb2gray` 权重和合成后灰度裁剪，再用伪逆求解，十个物体的法向与包内 `Normal_L2` 逐分量绝对差均小于 10⁻¹¹。未执行外部 MATLAB 脚本。

| 计算口径 | Ball | Pot2 | 十物体等权平均 |
|---|---:|---:|---:|
| 官方 L2 法向，按示例评测全前景 | 4.0962° | 14.6500° | 15.3890° |
| 同一份官方法向，按本项目有效真值评测 | 4.0962° | 14.4938° | 15.3734° |
| 本项目 LS，按本项目有效真值评测 | 4.2895° | 14.7876° | 15.4645° |

Pot2 有 73 个前景真值为零向量，官方示例将其计为 90°。本项目在 35,278 个前景像素上求解，只评测 35,205 个有效真值。表中后两行对应 CSV 的 `official_l2_valid_deg` 和 `mae_deg`。它们共用评测范围，差异来自灰度合成、裁剪和光向单位化。
