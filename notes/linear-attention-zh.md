# 从 Softmax Attention 到 Linear Attention：为什么矩阵乘法顺序如此重要

[English version](./linear-attention-en.md) · [Recent work](../recent-work.md)

2026-12-09

## 1. 从矩阵乘法结合律出发

设序列长度为 $`N`$，Query、Key 和 Value 的维度均为 $`d`$，则 $`Q,K,V\in\mathbb{R}^{N\times d}`$，每一行对应一个 Token。

暂时去掉 Softmax 和因果掩码，矩阵乘法满足结合律：

```math
(QK^\top)V=Q(K^\top V).
```

下面逐步标出两种计算路径的输入和输出矩阵形状：

![矩阵乘法顺序对比：先 QK 后 V，或先 KV 后 Q](./assets/associativity-shapes.svg)

```math
\begin{aligned}
\underbrace{Q}_{N\times d}\underbrace{K^\top}_{d\times N}
&=\underbrace{A}_{N\times N},\\
\underbrace{A}_{N\times N}\underbrace{V}_{N\times d}
&=\underbrace{O}_{N\times d}.
\end{aligned}
```

```math
\begin{aligned}
\underbrace{K^\top}_{d\times N}\underbrace{V}_{N\times d}
&=\underbrace{S}_{d\times d},\\
\underbrace{Q}_{N\times d}\underbrace{S}_{d\times d}
&=\underbrace{O}_{N\times d}.
\end{aligned}
```

两种计算顺序的成本差异非常大：

| 计算顺序 | 中间矩阵尺寸 | 总计算复杂度 |
|---|---|---|
| $`(QK^\top)V`$ | $`N\times N`$ | $`O(N^2d)`$ |
| $`Q(K^\top V)`$ | $`d\times d`$ | $`O(Nd^2)`$ |

例如 $`N=8192`$、$`d=128`$ 时，中间矩阵的逻辑元素数量从 67,108,864 降至 16,384，缩小 4096 倍；两次矩阵乘法的理论计算量缩小约 64 倍。

这是理论计算量比较，不代表实际 GPU 加速比。FlashAttention 已经能够避免将完整注意力矩阵物化到高带宽显存（HBM）。

## 2. 为什么 Softmax 阻碍了结合律？

对于单个 Query $`q`$，将各 Token 的向量视为列向量，标准缩放点积注意力的输出可写成行向量：

```math
o^\top=\frac{\sum_i\exp(q^\top k_i/\sqrt d)v_i^\top}
{\sum_i\exp(q^\top k_i/\sqrt d)}.
```

Softmax 包含指数化与归一化。真正阻碍提前聚合 KV 的是指数相似度对 Q 和 K 的耦合：

```math
e^{qk}\ne e^qe^k.
```

例如 $`q=2,k=3`$ 时，左侧为 $`e^6`$，右侧为 $`e^5`$。因此无法直接将 Query 提取到求和之外，提前计算与 Query 无关的 $`K^\top V`$。

归一化本身并不是根本障碍。如果相似度函数可以分离，分母就可以单独计算。

## 3. 利用特征映射分离 Q 和 K

假设相似度函数能够写成有限维向量点积：

```math
f(q,k)=\phi(q)^\top\phi(k).
```

其中 $`\phi:\mathbb{R}^d\to\mathbb{R}^r`$ 为特征映射（Feature Map），映射维度 $`r`$ 不必等于原维度 $`d`$。若要保持非负归一化权重，还需要相似度非负且分母非零。

### 3.1 先展开指数函数，再构造特征映射

先从标量输入开始（$`d=1`$），此时 Softmax 的指数相似度是 $`e^{qk}`$。指数函数在零点的泰勒展开（麦克劳林展开）为：

```math
e^x=1+x+\frac{x^2}{2!}+\frac{x^3}{3!}+\frac{x^4}{4!}+\cdots.
```

将 $`x=qk`$ 代入：

```math
\begin{aligned}
e^{qk}
&=1+qk+\frac{(qk)^2}{2!}+\frac{(qk)^3}{3!}+\cdots\\
&=1+qk+\frac{q^2k^2}{2!}+\frac{q^3k^3}{3!}+\cdots\\
&=1\cdot1+q\cdot k
+\frac{q^2}{\sqrt{2!}}\cdot\frac{k^2}{\sqrt{2!}}
+\frac{q^3}{\sqrt{3!}}\cdot\frac{k^3}{\sqrt{3!}}
+\cdots.
\end{aligned}
```

最后一步利用了 $`m!=\sqrt{m!}\sqrt{m!}`$，将阶乘分母平均分配给 Query 和 Key。现在，每一项都被拆成了两个互相独立的因子：

```math
\frac{(qk)^m}{m!}
=\underbrace{\frac{q^m}{\sqrt{m!}}}_{\text{query only}}
\underbrace{\frac{k^m}{\sqrt{m!}}}_{\text{key only}}.
```

左侧因子只依赖 Query，右侧因子只依赖 Key。这一步正是解除 Q 与 K 耦合的关键。

### 3.2 将分离后的各项写成向量点积

把所有只依赖 Query 的因子放进一个向量，把所有只依赖 Key 的因子放进另一个向量：

```math
e^{qk}=
\begin{bmatrix}
1 & q & q^2/\sqrt{2!} & q^3/\sqrt{3!} & \cdots
\end{bmatrix}
\begin{bmatrix}
1\\ k\\ k^2/\sqrt{2!}\\ k^3/\sqrt{3!}\\ \vdots
\end{bmatrix}.
```

向量点积的计算规则就是对应元素相乘再求和，因此恰好可以恢复上面的泰勒展开。这就是 Feature Map 的来源，而不是突然对 Q 和 K 进行某种未知变换。

为了让计算可以实际执行，将无限级数截断到第 $`M`$ 阶：

```math
\phi_M(x)=\begin{bmatrix}
1 & x & x^2/\sqrt{2!} & \cdots & x^M/\sqrt{M!}
\end{bmatrix}^\top.
```

于是：

```math
\phi_M(q)^\top\phi_M(k)
=\sum_{m=0}^M\frac{(qk)^m}{m!}
\approx e^{qk}.
```

例如 $`q=2`$、$`k=3`$，只保留到二阶（$`M=2`$）：

```math
\begin{bmatrix}1&2&4/\sqrt2\end{bmatrix}
\begin{bmatrix}1\\3\\9/\sqrt2\end{bmatrix}
=1+6+18=25.
```

这个结果与直接计算 $`qk=6`$ 的二阶泰勒多项式完全一致，但与精确指数值 $`e^6\approx403.429`$ 有明显差异。这里使用低阶展开只是为了演示分离原理，不代表实际模型的近似精度。

对于固定输入，无限项展开收敛到精确指数函数；有限项截断通常只是近似，部分截断阶数在任意输入下无法保证非负性。

### 3.3 推广到实际的多维 Query 和 Key

向量输入使用张量幂，而不是简单的逐元素乘方。例如 $`q=[q_1,q_2]^\top`$、$`k=[k_1,k_2]^\top`$ 时，二阶项会产生交叉项：

```math
\frac{(q^\top k)^2}{2}
=\frac{q_1^2k_1^2}{2}+q_1q_2k_1k_2+\frac{q_2^2k_2^2}{2}.
```

因此可以构造保留常数项、一阶项及二阶项的特征映射：

```math
\phi_2(x)=
\begin{bmatrix}
1 & x_1 & x_2 & x_1^2/\sqrt2 & x_1x_2 & x_2^2/\sqrt2
\end{bmatrix}^\top.
```

它的点积恰好等于 $`1+q^\top k+(q^\top k)^2/2`$。对于标准 Attention 的缩放因子，只需先将 Q 和 K 分别乘以 $`d^{-1/4}`$ 再进行映射，使其内积等于 $`q^\top k/\sqrt d`$。

至此，原本耦合在指数函数内部的 Q 与 K，已经被改写成两个独立映射后的向量点积（有限维时通常是近似）。下一节就可以利用这个性质，将 Query 提取到历史 Token 的求和之外。

## 4. 对映射后的 Attention 使用结合律

将可分离的相似度函数代入：

```math
\begin{aligned}
o^\top
&=\frac{\sum_i\phi(q)^\top\phi(k_i)v_i^\top}{\sum_i\phi(q)^\top\phi(k_i)}\\
&=\frac{\phi(q)^\top\left(\sum_i\phi(k_i)v_i^\top\right)}
{\phi(q)^\top\left(\sum_i\phi(k_i)\right)}\\
&=\frac{\phi(q)^\top S}{\phi(q)^\top z}.
\end{aligned}
```

其中：

```math
S=\sum_i\phi(k_i)v_i^\top\in\mathbb{R}^{r\times d},\qquad
z=\sum_i\phi(k_i)\in\mathbb{R}^r.
```

### 矩阵形式及形状（非因果场景）

![映射后的矩阵计算：构造 S 和 z，计算分子分母，再归一化](./assets/mapped-attention-shapes.svg)

对每个 Token 独立执行特征映射，原本形状为 $`N\times d`$ 的 Q 和 K 变为 $`N\times r`$ 的 $`\Phi_Q`$ 和 $`\Phi_K`$，V 仍为 $`N\times d`$。

```math
\Phi_Q=
\begin{bmatrix}
\phi(q_1)^\top\\ \vdots\\ \phi(q_N)^\top
\end{bmatrix}_{N\times r},
\qquad
\Phi_K=
\begin{bmatrix}
\phi(k_1)^\top\\ \vdots\\ \phi(k_N)^\top
\end{bmatrix}_{N\times r}.
```

```math
\begin{aligned}
\underbrace{\Phi_K^\top}_{r\times N}
\underbrace{V}_{N\times d}
&=\underbrace{S}_{r\times d},\\
\underbrace{\Phi_K^\top}_{r\times N}
\underbrace{\mathbf{1}_N}_{N\times1}
&=\underbrace{z}_{r\times1},\\
\underbrace{\Phi_Q}_{N\times r}
\underbrace{S}_{r\times d}
&=\underbrace{U}_{N\times d},\\
\underbrace{\Phi_Q}_{N\times r}
\underbrace{z}_{r\times1}
&=\underbrace{b}_{N\times1},\\
O_{ij}&=U_{ij}/b_i.
\end{aligned}
```

分母 $`b`$ 的每个元素对应一个 Query，沿输出的 $`d`$ 个特征维度广播。两种计算顺序的最终输出均为 $`N\times d`$。这里使用单个全局状态，适用于所有 Query 均可访问同一组 Key 的非因果场景；因果 Attention 必须为每个 Query 使用对应的前缀状态，见第 6 节。

分子利用结合律和分配律重新组织计算，分母保留归一化功能。Value 不需要执行特征映射。

对于选定的相似度函数，在精确算术下，这种重排是等价的。但它不意味着近似后的相似度函数与原始 Softmax 完全等价。

## 5. 数值例子

假设 Key 为 $`[1,2,3]`$，Value 为 $`[10,20,30]`$，当前 Query 为 $`q=2`$。使用二阶泰勒特征映射 $`\phi(x)=[1,x,x^2/\sqrt 2]^\top`$。

原始指数得分为 $`[e^2,e^4,e^6]`$，近似得分为 $`[5,13,25]`$。

提前计算与 Query 无关的状态：

```math
S=\begin{bmatrix}60\\140\\360/\sqrt 2\end{bmatrix},
\qquad
z=\begin{bmatrix}3\\6\\14/\sqrt 2\end{bmatrix}.
```

Query 映射为 $`\phi(q)^\top=[1,2,4/\sqrt 2]`$，因此：

```math
\phi(q)^\top S=60+280+720=1060,
```

```math
\phi(q)^\top z=3+12+28=43.
```

最终输出为 $`1060/43\approx24.651`$，与逐个计算近似相似度后加权求和完全一致：

```math
\frac{5(10)+13(20)+25(30)}{5+13+25}.
```

将同一个数值例子写成完整矩阵乘法（$`t=3`$、$`d=1`$、$`r=3`$）：

```math
\begin{aligned}
\underbrace{\begin{bmatrix}
1&1&1\\
1&2&3\\
1/\sqrt2&4/\sqrt2&9/\sqrt2
\end{bmatrix}}_{\Phi_K^\top:\,3\times3}
\underbrace{\begin{bmatrix}10\\20\\30\end{bmatrix}}_{V:\,3\times1}
&=\underbrace{\begin{bmatrix}60\\140\\360/\sqrt2\end{bmatrix}}_{S:\,3\times1},\\
\underbrace{\begin{bmatrix}
1&1&1\\
1&2&3\\
1/\sqrt2&4/\sqrt2&9/\sqrt2
\end{bmatrix}}_{\Phi_K^\top:\,3\times3}
\underbrace{\begin{bmatrix}1\\1\\1\end{bmatrix}}_{3\times1}
&=\underbrace{\begin{bmatrix}3\\6\\14/\sqrt2\end{bmatrix}}_{z:\,3\times1}.
\end{aligned}
```

```math
\underbrace{\begin{bmatrix}1&2&4/\sqrt2\end{bmatrix}}_{1\times3}
\underbrace{\begin{bmatrix}60\\140\\360/\sqrt2\end{bmatrix}}_{3\times1}
=\underbrace{[1060]}_{1\times1}.
```

分母则是 $`1\times3`$ 的 Query 行向量乘以 $`3\times1`$ 的 $`z`$，得到标量 43。将 $`1\times1`$ 的分子除以 43，即得到输出。

原始 Softmax Attention 的输出约为 $`28.509`$。差异来自指数核近似，而不是矩阵乘法顺序的改变。

## 6. 因果 Attention 与 Decode

自回归推理中，第 $`t`$ 个 Query 只能访问 $`i\le t`$ 的 Token，因此不能直接使用包含未来 Token 的全局状态。

```math
S_0=0,\quad z_0=0,
```

```math
S_t=S_{t-1}+\phi(k_t)v_t^\top,\qquad
z_t=z_{t-1}+\phi(k_t).
```

```math
o_t^\top=\frac{\phi(q_t)^\top S_t}{\phi(q_t)^\top z_t}.
```

状态不依赖未来的 Query，可以随着序列增长持续复用。Prefill 可以采用前缀扫描（Prefix Scan）或分块计算，不能简单地让全部因果 Query 访问同一个全局状态。

### 6.1 Full Attention：逐项计算运算量

假设只有一个 Attention Head，Query、Key、Value 的维度均为 $`d`$，因果序列长度为 $`N`$。对于位置 $`t`$ 的 Query，它需要关注包括自己在内的 $`t`$ 个 Key。

![Full Attention 单步 Decode：QK 得分、Softmax 和 Value 加权求和的具体矩阵形状](./assets/full-decode-shapes.svg)

下面是单个 Query 的完整矩阵形状变化。历史 Key 和 Value 矩阵 $`K_{\le t}`$、$`V_{\le t}`$ 均为 $`t\times d`$（包括当前 Token）；原始 Query 是 $`d\times1`$ 的列向量，转置后参与矩阵乘法。

```math
\begin{aligned}
\underbrace{q_t^\top}_{1\times d}
\underbrace{K_{\le t}^\top}_{d\times t}
&=\underbrace{a_t}_{1\times t},\\
\operatorname{softmax}\left(\underbrace{a_t/\sqrt d}_{1\times t}\right)
&=\underbrace{p_t}_{1\times t},\\
\underbrace{p_t}_{1\times t}
\underbrace{V_{\le t}}_{t\times d}
&=\underbrace{o_t^\top}_{1\times d}.
\end{aligned}
```

**步骤 A：计算 Query-Key 点积。** 将形状为 $`1\times d`$ 的 Query 与形状为 $`d\times t`$ 的 Key 矩阵相乘，得到 $`t`$ 个点积。每个点积需要 $`d`$ 次乘法和 $`d-1`$ 次加法：

```math
C_{QK}(t)=t(2d-1).
```

**步骤 B：缩放和 Softmax。** 以简单的数值稳定实现为例，需要对 $`t`$ 个得分缩放、寻找最大值、逐项减去最大值、计算指数、求和、逐项除以总和。这些操作各自需要 $`O(t)`$ 的计算量。由于指数、比较、除法与乘加运算的硬件成本不同，下面的主要点积 FLOP 统计不包含这一部分。

**步骤 C：对 Value 加权求和。** 将形状为 $`1\times t`$ 的权重向量与形状为 $`t\times d`$ 的 Value 矩阵相乘，得到 $`d`$ 个长度为 $`t`$ 的点积：

```math
C_{AV}(t)=d(2t-1).
```

因此，单步 Decode 中主要注意力运算量为：

```math
\begin{aligned}
C_{\mathrm{full}}(t)
&=t(2d-1)+d(2t-1)\\
&=4td-t-d\\
&\approx4td=O(td).
\end{aligned}
```

因果 Prefill 的逻辑得分矩阵和权重矩阵均为 $`N\times N`$，但只有包含对角线的下三角区域有效。Value 和最终输出均为 $`N\times d`$。第 $`t`$ 行只有 $`t`$ 个有效元素，而不是每一行都计算 $`N`$ 个有效连接。

对于因果 Prefill，需要计算所有位置的 Query。有效 Query-Key 连接数量形成下三角结构：

```math
\sum_{t=1}^N t=\frac{N(N+1)}2.
```

所以总计算量为：

```math
\begin{aligned}
C_{\mathrm{full,prefill}}
&=\sum_{t=1}^N [(4d-1)t-d]\\
&=(4d-1)\frac{N(N+1)}2-Nd\\
&\approx2dN(N+1)=O(N^2d).
\end{aligned}
```

如果不使用因果掩码，稠密 Attention 的主要计算量则约为 $`4N^2d`$。FlashAttention 改变计算执行方式和数据搬运开销，但不会减少逻辑上需要计算的注意力连接数量。

### 6.2 Linear Attention：逐项计算状态更新和查询的运算量

设映射后的 Query、Key 维度为 $`r`$，Value 维度仍然为 $`d`$。在特征映射已经完成的前提下，每个 Token 执行以下运算：

![Linear Attention 单步 Decode：特征映射、外积、状态更新、查询与归一化的具体矩阵形状](./assets/linear-decode-shapes.svg)

当前原始 Q、K、V 均为 $`d\times1`$ 的列向量。经过映射，$`\phi(q_t)`$、$`\phi(k_t)`$ 变为 $`r\times1`$，V 保持不变。整个递归步骤的矩阵形状如下：

```math
\begin{aligned}
\underbrace{\phi(k_t)}_{r\times1}
\underbrace{v_t^\top}_{1\times d}
&=\underbrace{\Delta S_t}_{r\times d},\\
\underbrace{S_{t-1}}_{r\times d}
+\underbrace{\Delta S_t}_{r\times d}
&=\underbrace{S_t}_{r\times d},\\
\underbrace{z_{t-1}}_{r\times1}
+\underbrace{\phi(k_t)}_{r\times1}
&=\underbrace{z_t}_{r\times1},\\
\underbrace{\phi(q_t)^\top}_{1\times r}
\underbrace{S_t}_{r\times d}
&=\underbrace{u_t}_{1\times d},\\
\underbrace{\phi(q_t)^\top}_{1\times r}
\underbrace{z_t}_{r\times1}
&=\underbrace{b_t}_{1\times1},\\
\underbrace{u_t}_{1\times d}/\underbrace{b_t}_{\text{scalar}}
&=\underbrace{o_t^\top}_{1\times d}.
\end{aligned}
```

其中 $`b_t`$ 是标量，沿分子的 $`d`$ 个元素广播。因果 Prefill 中，每处理一个位置就得到一行 $`1\times d`$ 的输出，将所有输出堆叠为 $`N\times d`$。若将所有前缀状态堆叠，逻辑形状为 $`N\times r\times d`$，归一化状态为 $`N\times r`$；但顺序递归只需要保留当前状态，并行 Kernel 则可能需要额外工作空间。

| 操作 | 矩阵形状或计算方式 | 运算量 |
|---|---|---:|
| 计算 $`\phi(k_t)v_t^\top`$ | $`(r\times1)(1\times d)`$ | $`rd`$ 次乘法 |
| 累加至 $`S_{t-1}`$ | $`r\times d`$ | $`rd`$ 次加法 |
| 更新 $`z_t`$ | 长度为 $`r`$ 的向量 | $`r`$ 次加法 |
| 计算 $`\phi(q_t)^\top S_t`$ | $`(1\times r)(r\times d)`$ | $`d(2r-1)`$ |
| 计算 $`\phi(q_t)^\top z_t`$ | 长度为 $`r`$ 的点积 | $`2r-1`$ |
| 对输出归一化 | $`d`$ 个元素除以分母 | $`d`$ 次除法 |

将以上运算逐项相加，每次标量算术操作记为一次：

```math
\begin{aligned}
C_{\mathrm{linear}}(t)
&=rd+rd+r+d(2r-1)+(2r-1)+d\\
&=4rd+3r-1\\
&=O(rd).
\end{aligned}
```

注意公式中已经没有 $`t`$。每一步只更新并查询固定大小的状态，不需要遍历历史 Token。

按照上述递归方式处理全部 $`N`$ 个位置，Prefill 运算量为：

```math
C_{\mathrm{linear,prefill}}
=N(4rd+3r-1)=O(Nrd).
```

这是直接递归实现的运算量，不是所有并行或分块 Kernel 的精确运算量。此处暂不计算特征映射自身开销；一次融合乘加（FMA）按两次算术 FLOP 计数。除法按一次标量操作统计，不意味着它与加法具有相同的实际执行成本。

### 6.3 代入具体数值

假设序列长度 $`N=8192`$，Head Dimension $`d=128`$，示例特征映射维度 $`r=128`$。

在最后一个位置 $`t=8192`$，将上述抽象维度全部代入：

| 步骤 | 输入矩阵形状 | 输出矩阵形状 |
|---|---|---|
| Full：QK 得分 | 1×128 · 128×8192 | 1×8192 |
| Full：Softmax | 1×8192 | 1×8192 |
| Full：Value 加权求和 | 1×8192 · 8192×128 | 1×128 |
| Linear：Q、K 特征映射 | 各 128×1 | 各 128×1（示例 r） |
| Linear：KV 外积 | 128×1 · 1×128 | 128×128 |
| Linear：更新 S | 128×128 + 128×128 | 128×128 |
| Linear：更新 z | 128×1 + 128×1 | 128×1 |
| Linear：计算分子 | 1×128 · 128×128 | 1×128 |
| Linear：计算分母 | 1×128 · 128×1 | 1×1 |
| Linear：归一化 | 1×128 / 标量 | 1×128 |

两种 Attention 的输出形状完全相同，但只有 Full Attention 的单步 Decode 路径中存在长度为 8192、随序列增长的 Token 维度。

**Full Attention 的因果 Prefill：**

```math
\begin{aligned}
\text{有效连接数}
&=\frac{8192(8193)}2=33{,}558{,}528,\\
C_{\mathrm{full,prefill}}
&=511(33{,}558{,}528)-8192(128)\\
&=17{,}147{,}359{,}232.
\end{aligned}
```

**Linear Attention 的递归 Prefill：**

```math
\begin{aligned}
C_{\mathrm{linear,step}}
&=4(128)(128)+3(128)-1\\
&=65{,}919,\\
C_{\mathrm{linear,prefill}}
&=8192(65{,}919)=540{,}008{,}448.
\end{aligned}
```

**Full Attention 在位置 8192 的单步 Decode：**

```math
C_{\mathrm{full}}(8192)
=4(8192)(128)-8192-128
=4{,}185{,}984.
```

而 Linear Attention 在相同位置仍然只需要 65,919 次标量算术操作。

| 阶段 | Full Attention（主要点积） | Linear Attention（状态更新及查询） | Full / Linear |
|---|---:|---:|---:|
| 因果 Prefill | 17.147 G | 0.540 G | 31.75 倍 |
| 单步 Decode | 4.186 M | 65,919 | 63.50 倍 |

以上是示例算术运算量，不是实际运行速度的提升倍数。Full Attention 的额外 Softmax 操作与 Linear Attention 的特征映射计算均未计入。数据访问、Kernel 启动开销及 GPU 利用率也会影响最终性能。

特别注意：$`r=128`$ 只是为了说明复杂度而设定的示例，并不是前文二阶泰勒映射在 $`d=128`$ 时的实际维度。后者需要：

```math
r=1+d+\frac{d(d+1)}2=8385.
```

如此大的映射维度可能使 Linear Attention 在该序列长度下失去计算优势。

### 6.4 历史缓存空间的具体推导

Full Attention 每个 Head 保存 $`N`$ 个 Key 和 $`N`$ 个 Value 向量：

```math
M_{\mathrm{full}}=2Nd\quad\text{elements}.
```

Linear Attention 保存一个 $`r\times d`$ 状态矩阵以及一个长度为 $`r`$ 的归一化向量：

```math
M_{\mathrm{linear}}=rd+r\quad\text{elements}.
```

假设所有缓存元素均使用 FP16（每元素 2 Bytes），代入同样的数据：

```math
\begin{aligned}
B_{\mathrm{full}}
&=2(8192)(128)(2)=4{,}194{,}304\ \text{bytes}\\
&=4\ \text{MiB},\\
B_{\mathrm{linear}}
&=(128^2+128)(2)=33{,}024\ \text{bytes}\\
&=32.25\ \text{KiB}.
\end{aligned}
```

缓存容量相差约 127 倍。如果递归状态使用 FP32（每元素 4 Bytes），状态容量为 64.5 KiB，此时容量比约为 63.5 倍。

### 6.5 复杂度汇总

| 注意力机制 | Prefill 计算量 | 单步 Decode 计算量 | 单 Head 历史状态空间 |
|---|---|---|---|
| Full Softmax | $`O(N^2d)`$ | $`O(Nd)`$ | $`O(Nd)`$ |
| 经典核函数 Linear Attention | $`O(Nrd)`$ | $`O(rd)`$ | $`O(rd+r)`$ |

表中忽略特征映射本身、模型投影、临时缓冲区和具体实现开销。线性复杂度成立的前提是 $`r`$、$`d`$ 固定。

对推理基础设施而言，这意味着缓存对象可能从独立 KV Block 转变为递归状态检查点（State Checkpoint）。任意前缀复用仍可能需要保存多个状态；混合架构中的 Full Attention 层也仍然需要传统 KV Cache。

## 7. 真正的工程权衡

泰勒展开只是解释可分离指数核的一种方式，不代表 Linear Attention 的历史起源或所有实现。经典 Linear Transformer 使用 ELU + 1 等替代特征映射；Performer 则使用正交正随机特征近似 Softmax 核。

真正的研究问题是如何在较小的映射维度 $`r`$ 下，保持足够的表达能力、近似精度（如适用）以及数值稳定性。固定大小的聚合状态一般无法恢复任意历史 KV；增大 $`r`$ 也会增加计算与存储成本，削弱效率优势。

因此，Linear Attention 的核心并不是直接对原始 Softmax 使用结合律，而是构造可分离的相似度函数，让计算能够重新结合，并使历史状态独立于 Query。

## 参考文献

- Katharopoulos et al. [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://proceedings.mlr.press/v119/katharopoulos20a.html), ICML 2020.
- Choromanski et al. [Rethinking Attention with Performers](https://arxiv.org/abs/2009.14794), ICLR 2021（2020 年预印本）。
