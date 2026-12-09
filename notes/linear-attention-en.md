# From Softmax Attention to Linear Attention: Why the Order of Multiplication Matters

[中文版本](./linear-attention-zh.md) · [Recent work](../recent-work.md)

2026-12-09

## 1. Start with matrix associativity

Let the sequence length be $N$ and the query/key and value dimensions both be $d$:

- $Q,K,V\in\mathbb{R}^{N\times d}$.
- Each row represents one token.

Temporarily remove softmax and the causal mask. Matrix multiplication is associative:

$$
(QK^\top)V=Q(K^\top V).
$$

The two orders have very different costs:

| Order | Intermediate shape | Total arithmetic complexity |
|---|---|---|
| $(QK^\top)V$ | $N\times N$ | $O(N^2d)$ |
| $Q(K^\top V)$ | $d\times d$ | $O(Nd^2)$ |

For $N=8192$ and $d=128$, the logical intermediate shrinks from 67,108,864 to 16,384 elements (4096 times smaller). The two matrix multiplications require about 64 times less arithmetic in the second order.

These are theoretical comparisons, not measured GPU speedups. FlashAttention already avoids materializing the full score matrix in high-bandwidth memory (HBM).

## 2. Why softmax prevents reassociation

For a single query $q$, treat individual token vectors as columns. Scaled dot-product attention produces a row vector:

$$
o^\top=\frac{\sum_i \exp(q^\top k_i/\sqrt d)v_i^\top}{\sum_i \exp(q^\top k_i/\sqrt d)}.
$$

Softmax has two components: exponential similarity and normalization. The exponential couples the query and key:

$$
e^{qk}\ne e^q e^k.
$$

For example, $q=2$ and $k=3$ give $e^6$, not $e^5$. We cannot simply pull $q$ outside the sum and cache a query-independent $K^\top V$.

The normalization is not the fundamental obstacle: it can be computed separately if the similarity is separable.

## 3. Separate Q and K with a feature map

Suppose a similarity function admits a finite-dimensional representation

$$
f(q,k)=\phi(q)^\top\phi(k).
$$

Here $\phi:\mathbb{R}^d\to\mathbb{R}^r$ is a feature map, and $r$ need not equal $d$. For normalized attention, the similarity should be nonnegative and the denominator nonzero.

A useful way to understand the softmax kernel is its Taylor expansion. Start with scalar inputs (so $d=1$):

$$
e^{qk}=\sum_{m=0}^{\infty}\frac{q^mk^m}{m!}.
$$

Define

$$
\phi_M(x)=\begin{bmatrix}1 & x & x^2/\sqrt{2!} & \cdots & x^M/\sqrt{M!}\end{bmatrix}^\top.
$$

Then

$$
\phi_M(q)^\top\phi_M(k)=\sum_{m=0}^M\frac{(qk)^m}{m!}\longrightarrow e^{qk}.
$$

The infinite series is exact; finite truncation is generally approximate. Not all truncations preserve positivity for arbitrary inputs. In multiple dimensions, the analogous construction uses tensor powers and cross terms, not just elementwise powers. Scaling $q$ and $k$ by $d^{-1/4}$ accounts for the usual $1/\sqrt d$ factor.

## 4. Reassociate the mapped attention

Substitute the feature map into normalized attention:

$$
\begin{aligned}
o^\top
&=\frac{\sum_i \phi(q)^\top\phi(k_i)v_i^\top}{\sum_i\phi(q)^\top\phi(k_i)}\\
&=\frac{\phi(q)^\top\left(\sum_i\phi(k_i)v_i^\top\right)}
{\phi(q)^\top\left(\sum_i\phi(k_i)\right)}\\
&=\frac{\phi(q)^\top S}{\phi(q)^\top z}.
\end{aligned}
$$

where

$$
S=\sum_i\phi(k_i)v_i^\top\in\mathbb{R}^{r\times d},\qquad
z=\sum_i\phi(k_i)\in\mathbb{R}^r.
$$

The numerator uses associativity and distributivity; the denominator retains normalization. Value vectors do not require the feature mapping.

The reassociation is exact for the chosen kernel in exact arithmetic. It does not make an approximate kernel equivalent to the original softmax kernel.

## 5. A numerical example

Take scalar keys $[1,2,3]$, values $[10,20,30]$, and query $q=2$. Use the second-order Taylor feature map $\phi(x)=[1,x,x^2/\sqrt 2]^\top$.

The original exponential scores are $[e^2,e^4,e^6]$. The approximate scores are $[5,13,25]$.

Compute the query-independent states:

$$
S=\begin{bmatrix}60\\140\\360/\sqrt 2\end{bmatrix},
\qquad
z=\begin{bmatrix}3\\6\\14/\sqrt 2\end{bmatrix}.
$$

With $\phi(q)^\top=[1,2,4/\sqrt 2]$:

$$
\phi(q)^\top S=60+280+720=1060,
$$

$$
\phi(q)^\top z=3+12+28=43.
$$

The mapped attention output is $1060/43\approx24.651$, exactly the same as evaluating the approximate scores individually:

$$
\frac{5(10)+13(20)+25(30)}{5+13+25}.
$$

Original softmax attention gives approximately $28.509$. The discrepancy comes from approximating the exponential kernel, not from changing the multiplication order.

## 6. Causal attention and decoding

For autoregressive inference, query $q_t$ can only attend to positions $i\le t$. We must not aggregate future tokens into its state.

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

The state is query-independent and can be reused as the sequence grows. Prefill can use prefix scans or chunked computations; a single global state cannot serve every causal query.

| Attention mechanism | Prefill arithmetic | Per-token decode arithmetic | History state per head |
|---|---|---|---|
| Full softmax | $O(N^2d)$ | $O(Nd)$ | $O(Nd)$ |
| Classical kernel linear attention | $O(Nrd)$ | $O(rd)$ | $O(rd+r)$ |

This comparison excludes feature-map evaluation, model projections, temporary buffers, and implementation-dependent costs. The linear scaling assumes fixed $r$ and $d$.

For inference infrastructure, this changes what needs to be cached: individual KV blocks versus recurrent state checkpoints. Arbitrary prefix reuse may still require many checkpoints, and hybrid models may retain full-attention layers with conventional KV caches.

## 7. The real trade-off

Taylor expansion is a pedagogical example, not a claim about the historical origin of linear attention. Linear Transformers use an alternative feature map such as ELU + 1; Performers use positive orthogonal random features to approximate the softmax kernel.

The engineering question is how to keep $r$ small while maintaining sufficient expressivity, approximation quality (where relevant), and numerical stability. A fixed-size state cannot in general reconstruct arbitrary historical KV pairs. Increasing $r$ also increases compute and state storage, potentially eroding the efficiency advantage.

The central insight is not that softmax can be rearranged without modification. It is that a separable similarity kernel permits reassociation and query-independent accumulation.

## References

- Katharopoulos et al. [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://proceedings.mlr.press/v119/katharopoulos20a.html), ICML 2020.
- Choromanski et al. [Rethinking Attention with Performers](https://arxiv.org/abs/2009.14794), ICLR 2021 (preprint 2020).
