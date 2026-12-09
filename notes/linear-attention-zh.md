# 从 Softmax Attention 到 Linear Attention：为什么矩阵乘法顺序如此重要

[English version](./linear-attention-en.md) · [Recent work](../recent-work.md)

2026-12-09

## 1. 从矩阵乘法结合律出发

设序列长度为 $N$，Query、Key 和 Value 的维度均为 $d$，则 $Q,K,V\in\mathbb{R}^{N\times d}$，每一行对应一个 Token。

暂时去掉 Softmax 和因果掩码，矩阵乘法满足结合律：

$$
(QK^\top)V=Q(K^\top V).
$$

两种计算顺序的成本差异非常大：

| 计算顺序 | 中间矩阵尺寸 | 总计算复杂度 |
|---|---|---|
| $(QK^\top)V$ | $N\times N$ | $O(N^2d)$ |
| $Q(K^\top V)$ | $d\times d$ | $O(Nd^2)$ |

例如 $N=8192$、$d=128$ 时，中间矩阵的逻辑元素数量从 67,108,864 降至 16,384，缩小 4096 倍；两次矩阵乘法的理论计算量缩小约 64 倍。

这是理论计算量比较，不代表实际 GPU 加速比。FlashAttention 已经能够避免将完整注意力矩阵物化到高带宽显存（HBM）。

## 2. 为什么 Softmax 阻碍了结合律？

对于单个 Query $q$，将各 Token 的向量视为列向量，标准缩放点积注意力的输出可写成行向量：

$$
o^\top=\frac{\sum_i\exp(q^\top k_i/\sqrt d)v_i^\top}
{\sum_i\exp(q^\top k_i/\sqrt d)}.
$$

Softmax 包含指数化与归一化。真正阻碍提前聚合 KV 的是指数相似度对 Q 和 K 的耦合：

$$
e^{qk}\ne e^qe^k.
$$

例如 $q=2,k=3$ 时，左侧为 $e^6$，右侧为 $e^5$。因此无法直接将 Query 提取到求和之外，提前计算与 Query 无关的 $K^\top V$。

归一化本身并不是根本障碍。如果相似度函数可以分离，分母就可以单独计算。

## 3. 利用特征映射分离 Q 和 K

假设相似度函数能够写成有限维向量点积：

$$
f(q,k)=\phi(q)^\top\phi(k).
$$

其中 $\phi:\mathbb{R}^d\to\mathbb{R}^r$ 为特征映射（Feature Map），映射维度 $r$ 不必等于原维度 $d$。若要保持非负归一化权重，还需要相似度非负且分母非零。

为了理解如何近似 Softmax 的指数核，以标量输入为例（此时 $d=1$）：

$$
e^{qk}=\sum_{m=0}^{\infty}\frac{q^mk^m}{m!}.
$$

定义特征映射：

$$
\phi_M(x)=\begin{bmatrix}1&x&x^2/\sqrt{2!}&\cdots&x^M/\sqrt{M!}\end{bmatrix}^\top.
$$

则

$$
\phi_M(q)^\top\phi_M(k)
=\sum_{m=0}^M\frac{(qk)^m}{m!}\longrightarrow e^{qk}.
$$

无限项展开是精确的，截断为有限项后通常只是近似；部分截断阶数在任意输入下无法保证非负性。多维情况下需要张量幂及交叉项，而不是简单的逐元素乘方。将 q 和 k 分别乘以 $d^{-1/4}$ 可处理标准 Attention 的缩放因子。

## 4. 对映射后的 Attention 使用结合律

将可分离的相似度函数代入：

$$
\begin{aligned}
o^\top
&=\frac{\sum_i\phi(q)^\top\phi(k_i)v_i^\top}{\sum_i\phi(q)^\top\phi(k_i)}\\
&=\frac{\phi(q)^\top\left(\sum_i\phi(k_i)v_i^\top\right)}
{\phi(q)^\top\left(\sum_i\phi(k_i)\right)}\\
&=\frac{\phi(q)^\top S}{\phi(q)^\top z}.
\end{aligned}
$$

其中：

$$
S=\sum_i\phi(k_i)v_i^\top\in\mathbb{R}^{r\times d},\qquad
z=\sum_i\phi(k_i)\in\mathbb{R}^r.
$$

分子利用结合律和分配律重新组织计算，分母保留归一化功能。Value 不需要执行特征映射。

对于选定的相似度函数，在精确算术下，这种重排是等价的。但它不意味着近似后的相似度函数与原始 Softmax 完全等价。

## 5. 数值例子

假设 Key 为 $[1,2,3]$，Value 为 $[10,20,30]$，当前 Query 为 $q=2$。使用二阶泰勒特征映射 $\phi(x)=[1,x,x^2/\sqrt 2]^\top$。

原始指数得分为 $[e^2,e^4,e^6]$，近似得分为 $[5,13,25]$。

提前计算与 Query 无关的状态：

$$
S=\begin{bmatrix}60\\140\\360/\sqrt 2\end{bmatrix},
\qquad
z=\begin{bmatrix}3\\6\\14/\sqrt 2\end{bmatrix}.
$$

Query 映射为 $\phi(q)^\top=[1,2,4/\sqrt 2]$，因此：

$$
\phi(q)^\top S=60+280+720=1060,
$$

$$
\phi(q)^\top z=3+12+28=43.
$$

最终输出为 $1060/43\approx24.651$，与逐个计算近似相似度后加权求和完全一致：

$$
\frac{5(10)+13(20)+25(30)}{5+13+25}.
$$

原始 Softmax Attention 的输出约为 $28.509$。差异来自指数核近似，而不是矩阵乘法顺序的改变。

## 6. 因果 Attention 与 Decode

自回归推理中，第 $t$ 个 Query 只能访问 $i\le t$ 的 Token，因此不能直接使用包含未来 Token 的全局状态。

$$
S_0=0,\quad z_0=0,
$$

$$
S_t=S_{t-1}+\phi(k_t)v_t^\top,\qquad
z_t=z_{t-1}+\phi(k_t).
$$

$$
o_t^\top=\frac{\phi(q_t)^\top S_t}{\phi(q_t)^\top z_t}.
$$

状态不依赖未来的 Query，可以随着序列增长持续复用。Prefill 可以采用前缀扫描（Prefix Scan）或分块计算，不能简单地让全部因果 Query 访问同一个全局状态。

| 注意力机制 | Prefill 计算量 | 单步 Decode 计算量 | 单 Head 历史状态空间 |
|---|---|---|---|
| Full Softmax | $O(N^2d)$ | $O(Nd)$ | $O(Nd)$ |
| 经典核函数 Linear Attention | $O(Nrd)$ | $O(rd)$ | $O(rd+r)$ |

表中忽略特征映射本身、模型投影、临时缓冲区和具体实现开销。线性复杂度成立的前提是 $r$、$d$ 固定。

对推理基础设施而言，这意味着缓存对象可能从独立 KV Block 转变为递归状态检查点（State Checkpoint）。任意前缀复用仍可能需要保存多个状态；混合架构中的 Full Attention 层也仍然需要传统 KV Cache。

## 7. 真正的工程权衡

泰勒展开只是解释可分离指数核的一种方式，不代表 Linear Attention 的历史起源或所有实现。经典 Linear Transformer 使用 ELU + 1 等替代特征映射；Performer 则使用正交正随机特征近似 Softmax 核。

真正的研究问题是如何在较小的映射维度 $r$ 下，保持足够的表达能力、近似精度（如适用）以及数值稳定性。固定大小的聚合状态一般无法恢复任意历史 KV；增大 $r$ 也会增加计算与存储成本，削弱效率优势。

因此，Linear Attention 的核心并不是直接对原始 Softmax 使用结合律，而是构造可分离的相似度函数，让计算能够重新结合，并使历史状态独立于 Query。

## 参考文献

- Katharopoulos et al. [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://proceedings.mlr.press/v119/katharopoulos20a.html), ICML 2020.
- Choromanski et al. [Rethinking Attention with Performers](https://arxiv.org/abs/2009.14794), ICLR 2021（2020 年预印本）。
