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

### 3.1 Expand the exponential before defining the feature map

Start with scalar inputs ($d=1$), so the softmax similarity is $e^{qk}$. The Taylor series of the exponential around zero (the Maclaurin series) is

$$
e^x=1+x+\frac{x^2}{2!}+\frac{x^3}{3!}+\frac{x^4}{4!}+\cdots.
$$

Substitute $x=qk$:

$$
\begin{aligned}
e^{qk}
&=1+qk+\frac{(qk)^2}{2!}+\frac{(qk)^3}{3!}+\cdots\\
&=1+qk+\frac{q^2k^2}{2!}+\frac{q^3k^3}{3!}+\cdots\\
&=1\cdot1+q\cdot k
+\frac{q^2}{\sqrt{2!}}\cdot\frac{k^2}{\sqrt{2!}}
+\frac{q^3}{\sqrt{3!}}\cdot\frac{k^3}{\sqrt{3!}}
+\cdots.
\end{aligned}
$$

The last step uses $m!=\sqrt{m!}\sqrt{m!}$. Each term is now a product of a function of $q$ alone and a function of $k$ alone:

$$
\frac{(qk)^m}{m!}
=\underbrace{\frac{q^m}{\sqrt{m!}}}_{\text{query only}}
\underbrace{\frac{k^m}{\sqrt{m!}}}_{\text{key only}}.
$$

### 3.2 Turn the separated terms into a dot product

Collect the query-only factors in one vector and the key-only factors in another:

$$
e^{qk}=
\begin{bmatrix}
1 & q & q^2/\sqrt{2!} & q^3/\sqrt{3!} & \cdots
\end{bmatrix}
\begin{bmatrix}
1\\ k\\ k^2/\sqrt{2!}\\ k^3/\sqrt{3!}\\ \vdots
\end{bmatrix}.
$$

A dot product multiplies corresponding components and sums them, exactly reproducing the expanded series. This is where the feature map comes from; it is not an unexplained transformation applied to Q and K.

To obtain a finite computation, truncate the series at degree $M$:

$$
\phi_M(x)=\begin{bmatrix}
1 & x & x^2/\sqrt{2!} & \cdots & x^M/\sqrt{M!}
\end{bmatrix}^\top.
$$

Then

$$
\phi_M(q)^\top\phi_M(k)
=\sum_{m=0}^M\frac{(qk)^m}{m!}
\approx e^{qk}.
$$

For example, with $q=2$, $k=3$ and $M=2$:

$$
\begin{bmatrix}1&2&4/\sqrt2\end{bmatrix}
\begin{bmatrix}1\\3\\9/\sqrt2\end{bmatrix}
=1+6+18=25.
$$

This equals the second-order Taylor polynomial evaluated at $qk=6$, but differs from the exact value $e^6\approx403.429$. The low-order approximation is intentionally crude; it demonstrates the factorization, not a practical accuracy guarantee.

For fixed inputs, the infinite series converges to the exact exponential. A finite truncation is generally approximate, and not all truncations preserve positivity for arbitrary inputs.

### 3.3 Extend the construction to real query and key vectors

For vector inputs, the same idea uses tensor powers rather than elementwise powers. For example, let $q=[q_1,q_2]^\top$ and $k=[k_1,k_2]^\top$. The quadratic term includes a cross term:

$$
\frac{(q^\top k)^2}{2}
=\frac{q_1^2k_1^2}{2}+q_1q_2k_1k_2+\frac{q_2^2k_2^2}{2}.
$$

A feature map that reproduces the constant, linear, and quadratic terms is

$$
\phi_2(x)=
\begin{bmatrix}
1 & x_1 & x_2 & x_1^2/\sqrt2 & x_1x_2 & x_2^2/\sqrt2
\end{bmatrix}^\top.
$$

Its dot product is exactly $1+q^\top k+(q^\top k)^2/2$. To account for scaled dot-product attention, apply this mapping to $d^{-1/4}q$ and $d^{-1/4}k$, whose inner product is $q^\top k/\sqrt d$.

The crucial result is that the approximate similarity is now a dot product of independently mapped queries and keys. The next section uses that property to move the query outside the sum over historical tokens.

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
