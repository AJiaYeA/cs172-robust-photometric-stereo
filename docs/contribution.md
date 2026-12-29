### 一、项目速览

#### 项目摘要

- 本项目研究固定视点、已知光照条件下，阴影与镜面高光对光度立体法向估计的影响，以及鲁棒估计在有限光源条件下的有效性。
- 实现普通最小二乘、亮度截尾最小二乘和基于 Geman–McClure 损失的迭代重加权最小二乘方法。
- 通过合成球面受控实验，分别量化遮挡、高光及其叠加造成的误差，并在 DiLiGenT 数据集的十个物体上评估各方法的表现。
- 通过逐级减少光源、等量随机删灯以及不同光源方向分布的对照实验，分析灯数和光照方向分布如何影响亮度筛选的收益。
- 通过交互式演示，将物体的平均角误差与具体像素的拟合结果联系起来，逐灯检查亮度、残差、截尾决策和权重。

#### 项目贡献

1. **等量随机删灯对照与收益分解**

   删除最亮和最暗的观测后，与随机删去同样数量的观测相比，法向估计能改善多少？我们在普通最小二乘 $A$ 和亮度截尾 $B$ 之外引入随机保留组 $R$。用 $E$ 表示平均角误差，得到

   $$\underbrace{E_A-E_B}_{\text{Net Benefit}}=\underbrace{E_A-E_R}_{\text{Random Subsampling}}+\underbrace{E_R-E_B}_{\text{Selection Advantage}}.$$

   两项分别衡量随机减少观测后的误差变化，以及亮度筛选相对随机保留的优势。
2. **有限光源条件下的鲁棒性边界分析**

   我们改变灯数和截尾强度，并在 12 灯下比较三种方向分布，观察硬删除和软加权何时失去优势。遮挡与高光在合成球面上分别控制。实拍物体的材质与形状同时变化，无法单独判断材质的影响。
3. **从整体误差到单次观测的可解释分析**
```
数据集整体性能 → 单个物体误差 → 单个像素误差
    → 单盏灯的实测亮度、拟合亮度、残差、截尾去留和权重
```
在 [Streamlit 演示](../app.py) 中，可用预设案例或输入前景像素坐标，检查各方法的角误差、求解状态和回退原因，再按灯号查看对应照片。每个[预设案例](../results/demo_cases.json)都从该物体和灯组的有效像素中，选取指定方法直接求解成功、相对 LS 改善或退化幅度最大的点。

### 二、基础理论

#### 朗伯反射模型

在只有直接光照、光路无遮挡的朗伯模型中，表面一点的漫反射亮度取决于三个因素。
- 光源的强度。
- 物体自身的反射能力。
- 光源方向与物体表面法向之间的夹角。

校正光强后，令 $\rho(x)$ 为有效漫反射系数，$\mathbf S$ 为指向光源的单位向量，$\mathbf N(x)$ 为单位法向。两者的夹角为 $\theta$，则

$$I(x)=\rho(x)\max(0,\mathbf S\cdot\mathbf N(x))=\rho(x)\max(0,\cos\theta).$$

在表面朝向光源时，上式简化为 $I(x)=\rho(x)\cos\theta$。

#### 光度立体的目标与假设

推导线性光度立体模型时采用以下假设。
- 物体符合朗伯反射模型。
- 只考虑直接漫反射，推导时假设表面朝向光源且光路无遮挡。
- 光源方向及各通道光强已知，相机响应近似线性。
- 相机和物体的相对位置保持不变。
- 使用不同方向的光源进行拍摄。

固定相机和物体，在 $n$ 个方向的光照下分别拍摄，逐像素估计表面法向和反照率尺度。本项目评测法向角误差，不做深度积分或完整三维重建。

#### 成像模型

取图像中的一个像素 $(x,y)$。

假设我们在不同光照条件下拍摄了 $n$ 张图像，已知以下信息。

1. 第 $j$ 盏灯的单位光向 $\mathbf S_j=(S_{jx},S_{jy},S_{jz})^T$，其中 $j=1,2,\ldots,n$。
2. 该像素在各盏灯下经光强校正后的亮度 $I_1(x,y),I_2(x,y),\ldots,I_n(x,y)$。

需要求解的量有两个。

1. 该像素对应的单位表面法向 $\mathbf N(x,y)=(N_x(x,y),N_y(x,y),N_z(x,y))^T$，满足 $\|\mathbf N(x,y)\|=1$。
2. 该表面点的有效反照率 $\rho(x,y)$，其中包含相机响应的公共比例因子。

令 $\mathbf V_j=\mathbf S_j$，$\mathbf g(x,y)=\rho(x,y)\mathbf N(x,y)$。在上述理想受光条件下，

$$I_j(x,y)=\rho(x,y)\mathbf S_j^T\mathbf N(x,y)=\mathbf V_j^T\mathbf g(x,y).$$

要唯一确定 $\mathbf g(x,y)$，光源矩阵必须满列秩，即至少有三个线性无关的光向。

#### 最小二乘法

对于每一个像素，建立一个线性方程组。形成矩阵方程 $$\begin{bmatrix}I_1(x,y)\\I_2(x,y)\\\vdots\\I_n(x,y)\end{bmatrix}=\begin{bmatrix}\mathbf V_1^T\\\mathbf V_2^T\\\vdots\\\mathbf V_n^T\end{bmatrix}\mathbf g(x,y),$$
即 $$\mathbf I=\mathbf V\mathbf g.$$

实际观测通常无法同时满足全部方程。最小二乘法选择使残差平方和最小的 $\mathbf g$，即

$$\hat{\mathbf g}=\arg\min_{\mathbf g}\|\mathbf I-\mathbf V\mathbf g\|_2^2.$$

定义误差函数：$$E(\mathbf g)=\|\mathbf I-\mathbf V\mathbf g\|_2^2$$
对 $\mathbf g$ 求导：$$\frac{\partial E}{\partial\mathbf g}=-2\mathbf V^T\mathbf I+2\mathbf V^T\mathbf V\mathbf g$$
令导数为零：$$\mathbf V^T\mathbf V\mathbf g=\mathbf V^T\mathbf I$$

当 $\mathbf V$ 满列秩时：$$
\hat{\mathbf g}=(\mathbf V^T\mathbf V)^{-1}\mathbf V^T\mathbf I$$
也可以通过伪逆表示：$$\hat{\mathbf g}=\mathbf V^\dagger\mathbf I.$$

项目的普通最小二乘基线使用双精度 `numpy.linalg.lstsq` 求解，避免显式求逆。

#### 恢复反照率和表面法向

由于 $\|\mathbf N(x,y)\|=1$ 且 $\rho(x,y)\geq0$，有 $\|\mathbf g(x,y)\|=\|\rho(x,y)\mathbf N(x,y)\|=\rho(x,y)$。

对有效估计 $\|\hat{\mathbf g}(x,y)\|>10^{-12}$，可恢复

$$\hat\rho(x,y)=\|\hat{\mathbf g}(x,y)\|,\qquad \hat{\mathbf N}(x,y)=\frac{\hat{\mathbf g}(x,y)}{\hat\rho(x,y)}.$$

#### 鲁棒光度立体

实际观测偏离上述线性模型的常见原因包括

1. 自阴影。当表面背向光源时，$\cos\theta<0$，线性模型会预测负亮度，而直接漫反射分量为零。
2. 投射阴影。即使表面朝向光源，光路也可能受到遮挡。
3. 镜面高光。视向接近镜面反射方向时，亮度可能明显高于漫反射预测值。
4. 传感器噪声和标定误差也会使观测亮度产生偏差。

将这些偏差记为 $\epsilon_j(x,y)$，观测可写成

$$I_j(x,y)=\mathbf V_j^T\mathbf g(x,y)+\epsilon_j(x,y).$$

最小二乘对残差取平方，少数大偏差就可能明显改变估计法向。实拍图中的极端亮度或大残差只能提示模型失配，无法据此确定某次观测一定对应阴影或高光。

### 三、实验设计

#### 整体实验流程

```
              Input Data
                  │
       ┌──────────┴──────────┐
       │                     │
 Synthetic Sphere      DiLiGenT Dataset
       │                     │
       └──────────┬──────────┘
                  │
         Data Preprocessing
                  │
          Construct I and V
                  │
     ┌────────────┼────────────┐
     │            │            │
     A            B            C
 Least Squares  Trimmed LS   GM-IRLS
     │            │            │
     └────────────┼────────────┘
                  │
            Estimate g
                  │
       Surface Normal Maps
                  │
      Compare with Ground Truth
                  │
         Mean Angular Error
                  │
     ┌────────────┼────────────┐
     │            │            │
  Synthetic    Full-light   Few-light
 Experiments  Experiments  Experiments
     │            │            │
     └────────────┼────────────┘
                  │
       Analysis & Interactive Demo
```

上图列出三种主要方法。实验五、六另设等量随机保留组 $R$，与两档亮度截尾配对比较。交互演示使用 DiLiGenT 实拍数据。

#### 数据准备

| 数据 | 目的 |
|---|---|
| Synthetic Sphere | 控制变量，独立研究不同异常的影响 |
| DiLiGenT Dataset | 验证方法在真实物体上的表现 |

其中，DiLiGenT 数据集中，我们使用了十个物体，每个物体包含：
- 96 张不同光照条件下的图像。
- 96 个经过标定的光源方向。
- 96 个经过标定的 RGB 光强。
- 前景掩膜。
- 真实表面法线图。

每张图片的分辨率为：$612\times512$，每个 RGB 通道采用 16-bit 精度。

#### 数据预处理

按 `filenames.txt` 的行号绑定图像、光向和 RGB 光强，抽灯时同步选取。对第 $j$ 盏灯的 16 位 RGB 图像，逐通道校正光强。
$$\left\{\begin{matrix}I_j^R=\frac{R_j}{65535E_j^R}\\I_j^G=\frac{G_j}{65535E_j^G}\\I_j^B=\frac{B_j}{65535E_j^B}\end{matrix}\right.$$
其中 $E_j^R,E_j^G,E_j^B$ 是数据集提供的各通道光源强度。

随后取三个通道的平均值：$$\boxed{I_j(x,y)=\frac{I_j^R+I_j^G+I_j^B}{3}}$$

将光源方向单位化：$$\mathbf S_j\leftarrow
\frac{\mathbf S_j}{\|\mathbf S_j\|}$$
求解使用未裁剪的线性亮度，保留大于 1 的校正值。选取 $n$ 盏灯时，将对应单位光向按行组成 $\mathbf V$。每个前景像素的线性拟合模型为

$$\underbrace{\mathbf I(x,y)}_{n\times1}\approx\underbrace{\mathbf V}_{n\times3}\underbrace{\mathbf g(x,y)}_{3\times1}.$$

全灯实验中 $n=96$。各方法从同一组输入出发，少灯实验只使用当前选中的观测。

#### 方法

**最小二乘**：
$$\hat{\mathbf g}_A=\arg\min_{\mathbf g}\sum_{j=1}^{n}(I_j-\mathbf V_j^T\mathbf g)^2$$

这是我们的基线算法。

**亮度截尾的最小二乘**：

对每个像素按校正亮度升序排列，亮度相同时按原灯号升序排列。

$$I_{\pi(1)}\leq I_{\pi(2)}\leq\cdots\leq I_{\pi(n)}.$$

截尾比例 $q$ 指每一端的比例。主设置为 $q=0.20$，强截尾为 $q=0.40$。从最暗端和最亮端各删除 $b=\lfloor qn\rfloor$ 条观测，保留 $m=n-2b$ 条。

保留下来的光源索引集合为：$$\mathcal J_B=\{\pi(b+1),\ldots,\pi(n-b)\}.$$

使用筛选之后的观测重新构建线性系统：$$\underbrace{\mathbf I_B}_{m\times1}\approx\underbrace{\mathbf V_B}_{m\times3}\underbrace{\mathbf g}_{3\times1}.$$
求解：$$\hat{\mathbf g}_B=\arg\min_{\mathbf g}\sum_{j\in\mathcal J_B}(I_j-\mathbf V_j^T\mathbf g)^2.$$

**Geman–McClure IRLS**：

Geman–McClure 鲁棒损失为：$$\mathcal L(r)=\frac{r^2}{\sigma^2+r^2}.$$

给定尺度 $\sigma$ 时，鲁棒目标函数为

$$F_\sigma(\mathbf g)=\sum_{j=1}^{n}\frac{(I_j-\mathbf V_j^T\mathbf g)^2}{\sigma^2+(I_j-\mathbf V_j^T\mathbf g)^2}.$$

对于很大的残差：$$\lim_{r\rightarrow\infty}\frac{r^2}{\sigma^2+r^2}=1$$
这意味着异常观测产生的损失会逐渐饱和。

使用最小二乘的结果初始化：$$\mathbf g^{(0)}=\hat{\mathbf g}_A.$$

在第 $t$ 轮迭代中：$$r_j^{(t)}=I_j-\mathbf V_j^T\mathbf g^{(t)}$$

[当前实现](../photometric/robust.py)在每一轮按像素更新尺度。先计算当轮残差相对其中位数的绝对偏差中位数（MAD），再应用尺度下限和倍率。

$$\operatorname{MAD}^{(t)}=\operatorname{median}_j\left|r_j^{(t)}-\operatorname{median}_i(r_i^{(t)})\right|,$$
$$\sigma^{(t)}=2.5\max(1.4826\,\operatorname{MAD}^{(t)},0.001).$$

根据 Geman–McClure 损失，可以得到 IRLS 对应的权重：$$w_j^{(t)}=\left(1+\left(\frac{r_j^{(t)}}{\sigma^{(t)}}\right)^2\right)^{-2},$$
同一轮、同一像素内，残差绝对值越大，权重越小。

将 $\mathbf V$ 的第 $j$ 行和对应亮度 $I_j$ 同时乘以 $\sqrt{w_j^{(t)}}$ 后重解最小二乘，等价于

$$\mathbf g^{(t+1)}
=\arg\min_{\mathbf g}\sum_{j=1}^{n}w_j^{(t)}(I_j-\mathbf V_j^T\mathbf g)^2.$$

如果满足：$$\frac{\|\mathbf g^{(t+1)}-\mathbf g^{(t)}\|}{\max(\|\mathbf g^{(t)}\|,10^{-12})}<10^{-4}$$
或者已经执行了十轮迭代，就停止计算。由于尺度逐轮更新，不能将迭代结果等同于固定尺度目标的全局最优解。

| | A | B | C |
|---|---|---|---|
| 方法 | LS | Trimmed LS | GM-IRLS |
| 判断依据 | 无 | Pixel Intensity | Residual |
| 权重范围 | 1 | 0 或 1 | $(0,1]$ |
| 策略 | Equal Weighting | Hard Selection | Soft Weighting |
| 需要迭代 | 否 | 否 | 是 |

**退化与回退**

有效行少于 3、矩阵秩小于 3、二范数条件数超过 $10^6$、解含非有限值或 $\|\hat{\mathbf g}\|\leq10^{-12}$ 时，判定求解失败。若 A 有解，B、C 和随机保留组 R 失败时均回退至同一像素、同一灯组的 A，回退结果计入主表。若 A 无解，所有方法共同排除该像素。

#### 评价指标

将真值法向 $\mathbf N_{GT}(x,y)$ 与预测法向 $\hat{\mathbf N}(x,y)$ 分别归一化，点积即为夹角的余弦。逐像素角误差（Angular Error，单位为度）为

$$\theta(x,y)=\arccos\!\left(\operatorname{clip}\!\left(\mathbf N_{GT}(x,y)^T\hat{\mathbf N}(x,y),-1,1\right)\right)\frac{180}{\pi}.$$

将点积限制在 $[-1,1]$ 内，避免浮点误差导致反余弦计算失败。

对每个物体和灯组，评测集合 $\Omega$ 包含前景内真值有限且非零、并且 A 有解的像素。真值只用于评测和结果分析，不参与法向求解。物体的平均角误差为

$$\mathrm{MAE}=\frac{1}{|\Omega|}\sum_{(x,y)\in\Omega}\theta(x,y).$$
数值越小，说明恢复出来的法向越准确。

对于十个物体，我们使用

$$\overline{\mathrm{MAE}}=\frac{1}{10}\sum_{i=1}^{10}\mathrm{MAE}_i.$$
每个物体拥有相同的权重，避免前景面积较大的物体主导整体结果。

对同一物体和同一组输入灯，记方法 $M$ 的平均角误差为 $E_M$，相对 A 的收益为

$$\Delta_M=E_A-E_M,\qquad M\in\{B,C,R\}.$$

| 结果 | 含义 |
|---|---|
| $\Delta>0$ | Improvement，精度改善 |
| $\Delta=0$ | No change，精度持平 |
| $\Delta<0$ | Degradation，精度退化 |

下文统计少灯实验的改善、持平和退化次数时，将单次试验的十物体平均收益绝对值不超过 $0.001^\circ$ 的情况记为持平。

### 四、实验流程

#### 实验一：验证传统光度立体的实现。

**目标**　用 DiLiGenT 官方 L2 法向核对普通最小二乘基线及评测流程。

**实验设置**
- Dataset：DiLiGenT。
- Objects：10。
- Number of light sources：$n=96$。
- Method：Ordinary Least Squares。
- Metric：Mean Angular Error。

**流程**
```
96 Input Images
       ↓
Intensity Calibration
       ↓
Construct I and V
       ↓
Solve Least Squares
       ↓
Recover Surface Normals
       ↓
Compare with Ground Truth
       ↓
Compare with Official Baseline
```
**结果**

| 方法 | Mean Angular Error |
|---|---:|
| DiLiGenT Official LS，官方评测口径 | 15.3890° |
| DiLiGenT Official LS，项目评测口径 | 15.3734° |
| Our LS | 15.4645° |

前两行使用同一份官方法向。官方示例对全前景评测，Pot2 的 73 个零向量真值各计为 90°，本项目将其排除。后两行共用 377,903 个有效真值像素，差异来自灰度合成、亮度裁剪和光向单位化。详见[基线核验](stage2.md)和[逐物体结果](../results/ls/metrics.csv)。

**结论**
在相同评测范围内，本项目 LS 的十物体平均角误差比官方 L2 高约 0.0911°。后续实验均以本项目在相应灯组上的 LS 为基线。

#### 实验二：使用合成数据独立研究阴影和高光的影响。

对于一个单位球面上的位置 $(u,v)$，其朝向相机一侧的表面可以表示为：$$z=\sqrt{1-u^2-v^2}$$
对应的单位法向为：$$\mathbf N_{GT}(u,v)=\begin{bmatrix}u\\v\\\sqrt{1-u^2-v^2}\end{bmatrix}$$
这里 $u,v$ 是相对球心、以投影半径为单位的图像平面坐标，向右、向上为正，且 $u^2+v^2\leq1$。

反照率设置为：$$\rho(u,v)=0.55+0.10\sin(2.7u)\cos(2.1v)$$
所以我们事先知道：
- 每个像素的表面法向。
- 每个像素的反照率。
- 每盏灯的光源向量。

光源方向采用 DiLiGenT 中 Ball 的 96 个已标定方向。

我们分别构建五种情况。

0. Ideal Linear Model：严格按照线性方程生成：$$I_j=\rho(\mathbf N\cdot\mathbf S_j)$$ 这里允许负亮度存在。这是一个用于验证线性求解正确性的数学对照，现实相机无法产生这种负亮度。理论上应当能够精确恢复法向。

1. Diffuse Reflection with Self-shadow：加入物理上的非负约束：$$I_j=\rho\max(0,\mathbf N\cdot\mathbf S_j)$$
当表面背向光源时：$$\mathbf N\cdot\mathbf S_j<0$$
直接漫反射亮度被置为零，形成自阴影。

2. Cast Shadow：在球面前设置一个额外的遮挡球体。通过 Ray–Sphere Intersection 判断从表面点到光源的路径是否被挡住。定义可见性变量：$$M_j(x,y)=\begin{cases}1,&\text{Visible}\\0,&\text{Occluded}\end{cases}$$
则：$$I_j=M_j\rho\max(0,\mathbf N\cdot\mathbf S_j)$$
这里的阴影会随着光源方向发生移动。

3. Specular Reflection：在漫反射基础上，只对朝向光源的表面加入 Blinn–Phong 镜面反射项。

   $$I_{\text{spec},j}=k_s\max(0,\mathbf N\cdot\mathbf H_j)^p\,\mathbf 1_{\{\mathbf N\cdot\mathbf S_j>0\}}.$$

   其中 $\mathbf H_j=(\mathbf S_j+\mathbf D)/\|\mathbf S_j+\mathbf D\|$ 是半程向量，固定视向 $\mathbf D=(0,0,1)^T$。项目取 $k_s=0.5$、$p=60$。

4. Both：同时加入遮挡和镜面反射。被遮挡的区域不能接收到对应光源的直接漫反射和镜面反射。

另做一轮加噪对照，五组共用同一份零均值高斯噪声（$\sigma_{\text{noise}}=0.01$，随机种子 1720）。

**实验设置**
对于每一个实验组，分别运行：
- A：LS。
- B：Trimmed LS，$q=0.20$。
- B_strong：Trimmed LS，$q=0.40$。
- C：GM-IRLS。

下表为[无噪声全前景结果](../results/synthetic/errors.csv)。球面共有 58,128 个前景像素，Occlusion 和 Both 组各有 16 个像素因 A 无解被所有方法共同排除。其余三组使用全部前景像素。

| Condition | LS | B 20% | B 40% | IRLS |
|---|---:|---:|---:|---:|
| Ideal Linear | 0.00° | 0.00° | 0.00° | 0.00° |
| Diffuse | 1.53° | 1.23° | 0.25° | 0.47° |
| Occlusion | 4.89° | 4.48° | 2.84° | 3.34° |
| Specular | 5.14° | 2.95° | 1.06° | 1.88° |
| Both | 8.45° | 6.20° | 3.64° | 4.74° |

**结论**

以含自阴影的 Diffuse 组为基准，无噪声时，额外遮挡、高光及二者叠加分别使 LS 的平均角误差增加约 3.36°、3.61° 和 6.92°。这些增量取各组有效像素的均值之差。加噪后，Diffuse 组的强截尾误差为 2.35°，高于 LS 的 1.80°。

#### 实验三：研究鲁棒方法在真实数据上的表现

这些方法在真实物体上是否仍然有效？

**实验设置**

| Variable | Setting |
|---|---|
| Dataset | DiLiGenT |
| Number of objects | 10 |
| Number of light sources | 96 |
| Methods | LS、Trimmed LS、GM-IRLS |
| Trimming ratios | 0.20、0.40 |
| Evaluation metric | Mean Angular Error |

**结果**

下表为[逐物体平均角误差](../results/full/full.csv)（度）。主表保留 Bear 的全部 96 帧。各方法在有效真值像素上均直接求解成功，未发生回退。

| Object | LS | B 20% | B 40% | IRLS |
|---|---:|---:|---:|---:|
| Ball | 4.29 | 2.29 | **1.69** | 2.52 |
| Cat | 8.45 | 7.14 | **6.69** | 7.16 |
| Pot1 | 9.12 | 8.02 | **7.39** | 7.95 |
| Bear | 8.94 | **6.51** | 10.23 | 6.94 |
| Pot2 | 14.79 | 12.01 | **10.77** | 12.89 |
| Buddha | 15.13 | 12.28 | **10.99** | 12.25 |
| Goblet | 18.66 | 15.43 | **12.60** | 15.64 |
| Reading | 19.12 | 13.27 | 14.18 | **12.80** |
| Cow | 25.61 | 22.12 | **15.22** | 22.49 |
| Harvest | 30.55 | 26.45 | **22.24** | 27.32 |
| **Mean** | **15.46** | **12.55** | **11.20** | **12.80** |

下表使用[十物体汇总结果](../results/full/full_summary.csv)中未舍入到两位小数的均值计算改善量和相对降幅。相对降幅为平均改善量除以 LS 平均角误差。

| Method | MAE | Improvement | Relative Reduction |
|---|---:|---:|---:|
| LS | 15.46° | — | — |
| B 20% | 12.55° | +2.91° | 18.8% |
| B 40% | 11.20° | +4.26° | 27.6% |
| IRLS | 12.80° | +2.67° | 17.3% |

**结论**

96 灯下，B（$q=0.20$）与 C 在十个物体上均有改善。强截尾的平均误差最低，但在 Bear 上比 LS 高 1.29°。在单独的[帧范围敏感性检查](../results/full/full_bear_sensitivity.csv)中，仅用 Bear 第 21–96 帧时，强截尾误差为 6.24°，低于同组 LS 的 9.06°。

#### 实验四：研究亮度筛选策略本身的作用。

在 96 灯下，主设置 $q=0.20$ 每端删除 19 条观测。为比较暗端和亮端的作用，我们固定每个像素共删除 38 条、保留 58 条，分别测试以下三种策略。

1. Remove Dark Observations
```
[ 最暗38条 ] [        剩余58条        ]
     删除                保留
```
2. Remove Bright Observations
```
[        剩余58条        ] [ 最亮38条 ]
            保留                删除
```
3. Remove Both Tails
```
[ 最暗19条 ] [ 中间58条 ] [ 最亮19条 ]
     删除          保留         删除
```

**结果**

下表列出[十物体等权平均收益](../results/full/full_delete_variants.csv)与改善物体数，均以同一物体的 96 灯 LS 为基线。

| Strategy | Improvement | 改善物体数 |
|---|---:|---:|
| Remove Darkest | −1.2254° | 2/10 |
| Remove Brightest | +1.6487° | 8/10 |
| Remove Both Tails | +2.9114° | 10/10 |

**结论**

只删暗端时，十个物体中有八个的误差上升。只删亮端时，有八个物体的误差下降。三种等量删除策略中，双端截尾的平均收益最大。这个对照能比较删除策略的效果，无法从实拍亮度直接判定被删观测的物理成因。

#### 实验五：比较随机减少观测与按亮度筛选的效果

我们引入等量随机保留组 R，分别与 $q=0.20$ 和 $q=0.40$ 的 B 配对比较。

假设当前有 $n$ 条观测。截尾方法保留：$$m=n-2\lfloor qn\rfloor$$
R 不使用亮度信息，从当前 $n$ 盏灯中等概率、无放回地抽取 $m$ 盏。每个试次、灯数和截尾比例组合只抽一次，十个物体的所有像素共用这组灯号。B 则逐像素排序，所以不同像素保留的灯号可以不同。

定义随机选中的光源索引集合：$$\mathcal J_R\subseteq\{1,\ldots,n\}$$
满足：$$|\mathcal J_R|=|\mathcal J_B|=m$$
随后执行：$$\hat{\mathbf g}_R=\arg\min_{\mathbf g}\sum_{j\in\mathcal J_R}(I_j-\mathbf V_j^T\mathbf g)^2$$

在同一物体、同一试次、同一初始灯组下，净收益满足

$$\underbrace{E_A-E_B}_{\text{Net Improvement}}=\underbrace{E_A-E_R}_{\text{Random Subsampling}}+\underbrace{E_R-E_B}_{\text{Selection Advantage}}.$$

**结果**

下表摘自[配对统计](../results/subsets/subsets_pairs.csv)，取 $q=0.20$。每次先对十个物体等权平均，再对十次抽样取均值。

| 初始灯数 | B、R 各保留 | 随机减少观测 $E_A-E_R$ | 筛选相对优势 $E_R-E_B$ | 净收益 $E_A-E_B$ |
|---:|---:|---:|---:|---:|
| 96 | 58 | −0.0238° | +2.9352° | +2.9114° |
| 12 | 8 | −0.8325° | +2.7731° | +1.9406° |
| 8 | 6 | −1.4419° | +2.5525° | +1.1106° |
| 6 | 4 | −1.3596° | +1.4583° | +0.0987° |

**结论**

从 6 盏中保留 4 盏时，亮度筛选的平均角误差比随机保留低 1.4583°，但比使用全部 6 盏灯的 LS 只低 0.0987°。随机抽样也会改变保留光向的分布，因此不能把 $E_A-E_R$ 完全归因于数量变化，或把 $E_R-E_B$ 完全归因于识别出了阴影和高光。

#### 实验六：研究光源数量减少时的鲁棒性。

**实验设置**
项目中使用八档光源数量：$$n\in\{96,72,36,24,12,8,6,3\}$$

用种子 172 生成十组独立的 96 灯随机排列。每次取同一排列的前 $n$ 盏构成逐级缩小的灯组，所有物体共用相同灯号。B 和 C 仅在当前灯组内重新排序或加权。R 使用独立的随机数生成器（种子 1720）。[抽样记录](../results/subsets.json)保存了排列和 R 的灯号。

96 灯下 A、两档 B 和 C 直接复用实验三的结果，只有 R 重复抽样。其余各档先计算每次试验中十个物体的等权平均收益，再汇总十次试验。

**结果**

下表为[相对同组 LS 的平均收益](../results/subsets/subsets_pairs.csv) $E_A-E_M$，正值表示误差降低。B 的百分数为每端截尾比例，R 20% 与 B 20% 保留相同数量的观测。

| $n$ | B 20% | B 40% | IRLS | R 20% |
|---:|---:|---:|---:|---:|
| 96 | +2.911° | +4.264° | +2.669° | −0.024° |
| 72 | +2.841° | +4.099° | +2.634° | −0.066° |
| 36 | +2.736° | +3.562° | +2.512° | −0.106° |
| 24 | +2.256° | +2.983° | +2.322° | −0.192° |
| 12 | +1.941° | −0.140° | +1.756° | −0.832° |
| 8 | +1.111° | 0°\* | +1.170° | −1.442° |
| 6 | +0.099° | 0°\* | +0.602° | −1.360° |
| 3 | 0° | 0°\* | 0° | 0° |

\* 在 8、6、3 灯下，$q=0.40$ 的 B 和对应的 R 分别只保留 2、2、1 条观测，均不足以求解三维向量。所有可评测像素都[回退至 A](../results/subsets/subsets_summary.csv)，所以收益为零。

3 灯时，$q=0.20$ 的 B 每端删除 $\lfloor0.2\times3\rfloor=0$ 条，R 也保留全部 3 盏。满秩三灯下，三条方程已有唯一的零残差解，IRLS 的正权重不会改变这个解。即使观测含有异常，残差也可以为零，法向仍可能有误。

**结论**

- $q=0.20$ 时，从 96 灯到 6 灯的各档，B 的平均误差均低于等量随机保留组 R。
- 从 8 灯减到 6 灯，普通截尾的平均收益从 +1.111° 降至 +0.099°。十次抽样从全部改善变成 6 次改善、4 次退化。
- 强截尾在 12 灯时平均退化 0.140°，但十次抽样中仍有 6 次改善，收益的样本标准差为 2.236°。
- IRLS 在 6 灯时仍有 9 次改善，平均收益为 +0.602°。
- 按预设判据，同一方法在相邻两档中须满足较多灯时至少 8 次改善、较少灯时至少 8 次退化。[统计结果](../results/subsets/transitions.json)显示，两档截尾和 IRLS 均没有满足判据的相邻灯数，不能据此给出统一的临界灯数。

#### 实验七：研究光源方向分布的影响。

固定使用十二盏灯。每次以该次随机排列的第一盏灯为共同起点，按各物体自己的标定光向构造三种灯组。

1. Concentrated：
选择一盏起始灯，然后选择与其方向最接近的另外十一盏灯。光源方向比较集中。
2. Random：
使用随机排列中的前十二盏灯。作为普通随机采样对照组。
3. Dispersed：
从相同的起始灯开始，每次选取与当前已选光源集合最小夹角最大的灯。这种选择方式尽量让光源方向分散。

**结果**

下表为[十个物体、每个物体十次抽样的均值](../results/subsets/k12_directions.csv)。条件数取截尾或加权前的 $12\times3$ 光向矩阵的二范数条件数，平均夹角为 12 个光向两两之间 66 个夹角的均值。

| Distribution | Condition Number | Mean Angle | LS | B 20% | IRLS |
|---|---:|---:|---:|---:|---:|
| Concentrated | 9.94 | 12.97° | 18.05° | 17.68° | 17.23° |
| Random | 3.72 | 38.16° | 15.97° | 14.03° | 14.22° |
| Dispersed | 2.89 | 42.19° | 15.52° | 13.34° | 13.15° |

各方法的改善量均相对于本组 LS，用未舍入的角误差计算。

| Distribution | B Improvement | IRLS Improvement |
|---|---:|---:|
| Concentrated | +0.37° | +0.82° |
| Random | +1.94° | +1.76° |
| Dispersed | +2.18° | +2.37° |

**结论**

在本次 12 灯对照中，分散组的平均条件数最低，三种方法的平均角误差也都最低。与集中组相比，分散组的 LS 平均角误差从 18.05° 降至 15.52°。

### 五、核心结论

Finding 1：
在无噪声合成球面上，相对含自阴影的漫反射组，遮挡和高光叠加使 LS 的平均角误差增加 6.92°。

Finding 2：
在 DiLiGenT 十物体的 96 灯实验中，普通截尾、强截尾和 IRLS 相对 LS 平均改善 2.91°、4.26° 和 2.67°。强截尾在 Bear 上出现退化。

Finding 3：
在保留观测数相同时，按亮度筛选通常优于随机保留，但相对使用全部当前观测的 LS 未必有收益。

Finding 4：
在 6 灯下，IRLS 的平均收益高于普通截尾。到满秩 3 灯时，方程没有冗余，正权重无法改变 LS 解。

Finding 5：
固定为 12 盏灯时，集中组、随机组、分散组的平均角误差依次降低，三种方法都呈现这一趋势。