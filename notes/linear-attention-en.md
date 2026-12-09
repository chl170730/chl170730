# From Softmax Attention to Linear Attention: Why the Order of Multiplication Matters

[中文版本](./linear-attention-zh.md) · [Recent work](../recent-work.md)

2026-12-09

## 1. Start with matrix associativity

Let the sequence length be $`N`$ and the query/key and value dimensions both be $`d`$:

- $`Q,K,V\in\mathbb{R}^{N\times d}`$.
- Each row represents one token.

Temporarily remove softmax and the causal mask. Matrix multiplication is associative:

```math
(QK^\top)V=Q(K^\top V).
```

The shape of every input and output in the two multiplication paths is:

![Matrix multiplication order: QK followed by V, versus KV followed by Q](./assets/associativity-shapes.svg)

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

The two orders have very different costs:

| Order | Intermediate shape | Total arithmetic complexity |
|---|---|---|
| $`(QK^\top)V`$ | $`N\times N`$ | $`O(N^2d)`$ |
| $`Q(K^\top V)`$ | $`d\times d`$ | $`O(Nd^2)`$ |

For $`N=8192`$ and $`d=128`$, the logical intermediate shrinks from 67,108,864 to 16,384 elements (4096 times smaller). The two matrix multiplications require about 64 times less arithmetic in the second order.

These are theoretical comparisons, not measured GPU speedups. FlashAttention already avoids materializing the full score matrix in high-bandwidth memory (HBM).

## 2. Why softmax prevents reassociation

For a single query $`q`$, treat individual token vectors as columns. Scaled dot-product attention produces a row vector:

```math
o^\top=\frac{\sum_i \exp(q^\top k_i/\sqrt d)v_i^\top}{\sum_i \exp(q^\top k_i/\sqrt d)}.
```

Softmax has two components: exponential similarity and normalization. The exponential couples the query and key:

```math
e^{qk}\ne e^q e^k.
```

For example, $`q=2`$ and $`k=3`$ give $`e^6`$, not $`e^5`$. We cannot simply pull $`q`$ outside the sum and cache a query-independent $`K^\top V`$.

The normalization is not the fundamental obstacle: it can be computed separately if the similarity is separable.

## 3. Separate Q and K with a feature map

Suppose a similarity function admits a finite-dimensional representation

```math
f(q,k)=\phi(q)^\top\phi(k).
```

Here $`\phi:\mathbb{R}^d\to\mathbb{R}^r`$ is a feature map, and $`r`$ need not equal $`d`$. For normalized attention, the similarity should be nonnegative and the denominator nonzero.

### 3.1 Expand the exponential before defining the feature map

Start with scalar inputs ($`d=1`$), so the softmax similarity is $`e^{qk}`$. The Taylor series of the exponential around zero (the Maclaurin series) is

```math
e^x=1+x+\frac{x^2}{2!}+\frac{x^3}{3!}+\frac{x^4}{4!}+\cdots.
```

Substitute $`x=qk`$:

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

The last step uses $`m!=\sqrt{m!}\sqrt{m!}`$. Each term is now a product of a function of $`q`$ alone and a function of $`k`$ alone:

```math
\frac{(qk)^m}{m!}
=\underbrace{\frac{q^m}{\sqrt{m!}}}_{\text{query only}}
\underbrace{\frac{k^m}{\sqrt{m!}}}_{\text{key only}}.
```

### 3.2 Turn the separated terms into a dot product

Collect the query-only factors in one vector and the key-only factors in another:

```math
e^{qk}=
\begin{bmatrix}
1 & q & q^2/\sqrt{2!} & q^3/\sqrt{3!} & \cdots
\end{bmatrix}
\begin{bmatrix}
1\\ k\\ k^2/\sqrt{2!}\\ k^3/\sqrt{3!}\\ \vdots
\end{bmatrix}.
```

A dot product multiplies corresponding components and sums them, exactly reproducing the expanded series. This is where the feature map comes from; it is not an unexplained transformation applied to Q and K.

To obtain a finite computation, truncate the series at degree $`M`$:

```math
\phi_M(x)=\begin{bmatrix}
1 & x & x^2/\sqrt{2!} & \cdots & x^M/\sqrt{M!}
\end{bmatrix}^\top.
```

Then

```math
\phi_M(q)^\top\phi_M(k)
=\sum_{m=0}^M\frac{(qk)^m}{m!}
\approx e^{qk}.
```

For example, with $`q=2`$, $`k=3`$ and $`M=2`$:

```math
\begin{bmatrix}1&2&4/\sqrt2\end{bmatrix}
\begin{bmatrix}1\\3\\9/\sqrt2\end{bmatrix}
=1+6+18=25.
```

This equals the second-order Taylor polynomial evaluated at $`qk=6`$, but differs from the exact value $`e^6\approx403.429`$. The low-order approximation is intentionally crude; it demonstrates the factorization, not a practical accuracy guarantee.

For fixed inputs, the infinite series converges to the exact exponential. A finite truncation is generally approximate, and not all truncations preserve positivity for arbitrary inputs.

### 3.3 Extend the construction to real query and key vectors

For vector inputs, the same idea uses tensor powers rather than elementwise powers. For example, let $`q=[q_1,q_2]^\top`$ and $`k=[k_1,k_2]^\top`$. The quadratic term includes a cross term:

```math
\frac{(q^\top k)^2}{2}
=\frac{q_1^2k_1^2}{2}+q_1q_2k_1k_2+\frac{q_2^2k_2^2}{2}.
```

A feature map that reproduces the constant, linear, and quadratic terms is

```math
\phi_2(x)=
\begin{bmatrix}
1 & x_1 & x_2 & x_1^2/\sqrt2 & x_1x_2 & x_2^2/\sqrt2
\end{bmatrix}^\top.
```

Its dot product is exactly $`1+q^\top k+(q^\top k)^2/2`$. To account for scaled dot-product attention, apply this mapping to $`d^{-1/4}q`$ and $`d^{-1/4}k`$, whose inner product is $`q^\top k/\sqrt d`$.

The crucial result is that the approximate similarity is now a dot product of independently mapped queries and keys. The next section uses that property to move the query outside the sum over historical tokens.

## 4. Reassociate the mapped attention

Substitute the feature map into normalized attention:

```math
\begin{aligned}
o^\top
&=\frac{\sum_i \phi(q)^\top\phi(k_i)v_i^\top}{\sum_i\phi(q)^\top\phi(k_i)}\\
&=\frac{\phi(q)^\top\left(\sum_i\phi(k_i)v_i^\top\right)}
{\phi(q)^\top\left(\sum_i\phi(k_i)\right)}\\
&=\frac{\phi(q)^\top S}{\phi(q)^\top z}.
\end{aligned}
```

where

```math
S=\sum_i\phi(k_i)v_i^\top\in\mathbb{R}^{r\times d},\qquad
z=\sum_i\phi(k_i)\in\mathbb{R}^r.
```

### Matrix form and shapes (non-causal case)

![Mapped attention: build S and z, calculate numerator and denominator, normalize](./assets/mapped-attention-shapes.svg)

Apply the mapping to each token independently: $`Q,K`$ of shape $`N\times d`$ become $`\Phi_Q,\Phi_K`$ of shape $`N\times r`$, while $`V`$ remains $`N\times d`$.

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

The denominator $`b`$ is broadcast across the $`d`$ output columns of each row. Both the original and reassociated computations produce $`N\times d`$ outputs. This global-state matrix form is valid when all queries may attend to the same keys; for causal attention each query requires its own prefix state, as described in Section 6.

The numerator uses associativity and distributivity; the denominator retains normalization. Value vectors do not require the feature mapping.

The reassociation is exact for the chosen kernel in exact arithmetic. It does not make an approximate kernel equivalent to the original softmax kernel.

## 5. A numerical example

Take scalar keys $`[1,2,3]`$, values $`[10,20,30]`$, and query $`q=2`$. Use the second-order Taylor feature map $`\phi(x)=[1,x,x^2/\sqrt 2]^\top`$.

The original exponential scores are $`[e^2,e^4,e^6]`$. The approximate scores are $`[5,13,25]`$.

Compute the query-independent states:

```math
S=\begin{bmatrix}60\\140\\360/\sqrt 2\end{bmatrix},
\qquad
z=\begin{bmatrix}3\\6\\14/\sqrt 2\end{bmatrix}.
```

With $`\phi(q)^\top=[1,2,4/\sqrt 2]`$:

```math
\phi(q)^\top S=60+280+720=1060,
```

```math
\phi(q)^\top z=3+12+28=43.
```

The mapped attention output is $`1060/43\approx24.651`$, exactly the same as evaluating the approximate scores individually:

```math
\frac{5(10)+13(20)+25(30)}{5+13+25}.
```

The same numerical example in matrix form ($`t=3`$, $`d=1`$, $`r=3`$):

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

The denominator is a $`1\times3`$ row times the $`3\times1`$ vector $`z`$, yielding the scalar 43. Dividing the $`1\times1`$ numerator by 43 gives the output.

Original softmax attention gives approximately $`28.509`$. The discrepancy comes from approximating the exponential kernel, not from changing the multiplication order.

## 6. Causal attention and decoding

For autoregressive inference, query $`q_t`$ can only attend to positions $`i\le t`$. We must not aggregate future tokens into its state.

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

The state is query-independent and can be reused as the sequence grows. Prefill can use prefix scans or chunked computations; a single global state cannot serve every causal query.

### 6.1 Full attention: count the operations

Assume a single attention head, query/key and value dimensions $`d`$, and a causal sequence of $`N`$ tokens. At position $`t`$, the current query attends to $`t`$ keys, including its own.

![Full attention decode: QK scores, softmax and weighted V with numerical matrix shapes](./assets/full-decode-shapes.svg)

The complete shape flow for a single query is shown below. Here $`K_{\le t},V_{\le t}`$ each have shape $`t\times d`$, including the current token. The query is a column vector of shape $`d\times1`$ before transposition.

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

**Step A: compute query-key scores.** Multiplying a row vector of shape $`1\times d`$ by a key matrix of shape $`d\times t`$ gives $`t`$ dot products. Each dot product requires $`d`$ multiplications and $`d-1`$ additions:

```math
C_{QK}(t)=t(2d-1).
```

**Step B: scale and normalize.** For a simple numerically stable softmax, scale the $`t`$ scores, find their maximum, subtract it from each score, exponentiate, sum, and divide each exponential by the sum. Each of these passes costs $`O(t)`$. Exponentials, comparisons and divisions have different hardware costs from multiply-adds, so they are not included in the following main dot-product FLOP count.

**Step C: aggregate values.** Multiplying the resulting $`1\times t`$ weight vector by a $`t\times d`$ value matrix gives $`d`$ dot products of length $`t`$:

```math
C_{AV}(t)=d(2t-1).
```

The main attention arithmetic per decode step is therefore

```math
\begin{aligned}
C_{\mathrm{full}}(t)
&=t(2d-1)+d(2t-1)\\
&=4td-t-d\\
&\approx4td=O(td).
\end{aligned}
```

In causal prefill the logical score and weight matrices both have shape $`N\times N`$, with only the lower triangle (including the diagonal) valid. The value matrix and final output both have shape $`N\times d`$. Each successive row has $`t=1,2,\ldots,N`$ valid entries, not $`N`$ valid entries for every row.

For causal prefill, sum over all query positions. The number of allowed query-key pairs is triangular:

```math
\sum_{t=1}^N t=\frac{N(N+1)}2.
```

Hence

```math
\begin{aligned}
C_{\mathrm{full,prefill}}
&=\sum_{t=1}^N [(4d-1)t-d]\\
&=(4d-1)\frac{N(N+1)}2-Nd\\
&\approx2dN(N+1)=O(N^2d).
\end{aligned}
```

The leading term for non-causal dense attention would instead be $`4N^2d`$. FlashAttention changes the execution and memory traffic, not the number of logically required attention pairs.

### 6.2 Linear attention: count state updates and queries

Let the mapped query/key dimension be $`r`$. The value dimension remains $`d`$. Once the feature vectors are available, the recurrent formulation performs the following operations for each token:

![Linear attention decode: feature mapping, outer product, state updates, query and normalization](./assets/linear-decode-shapes.svg)

The current raw query, key and value are each $`d\times1`$ columns. After mapping, $`\phi(q_t)`$ and $`\phi(k_t)`$ are $`r\times1`$ columns; $`v_t`$ is unchanged. The entire recurrent step has the following shape flow:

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

Here $`b_t`$ is a scalar, broadcast across all $`d`$ numerator elements. During causal prefill, the same step produces one $`1\times d`$ output row at each position, which are stacked into an $`N\times d`$ matrix. A conceptual stack of all prefix states has shape $`N\times r\times d`$, with normalization states $`N\times r`$, but a sequential recurrence need only retain the current states. Parallel kernels may use extra workspace.

| Operation | Shape / calculation | Arithmetic count |
|---|---|---:|
| Compute $`\phi(k_t)v_t^\top`$ | $`(r\times1)(1\times d)`$ | $`rd`$ multiplications |
| Add to $`S_{t-1}`$ | $`r\times d`$ | $`rd`$ additions |
| Update $`z_t`$ | length $`r`$ | $`r`$ additions |
| Compute $`\phi(q_t)^\top S_t`$ | $`(1\times r)(r\times d)`$ | $`d(2r-1)`$ |
| Compute $`\phi(q_t)^\top z_t`$ | dot product of length $`r`$ | $`2r-1`$ |
| Normalize output | divide $`d`$ elements by the denominator | $`d`$ divisions |

Adding these costs, counting each scalar arithmetic operation as one:

```math
\begin{aligned}
C_{\mathrm{linear}}(t)
&=rd+rd+r+d(2r-1)+(2r-1)+d\\
&=4rd+3r-1\\
&=O(rd).
\end{aligned}
```

There is no $`t`$ in this expression. Every step updates the same-sized state and queries it once. Processing all $`N`$ positions with this recurrence gives

```math
C_{\mathrm{linear,prefill}}
=N(4rd+3r-1)=O(Nrd).
```

This is the arithmetic of a straightforward recurrent implementation, not a count for every parallel or chunked kernel. Feature-map evaluation costs are excluded. A fused multiply-add counts as two arithmetic FLOPs. Divisions are counted as one scalar operation here for bookkeeping, not as an assertion of equal latency.

### 6.3 Numerical comparison

Use $`N=8192`$, $`d=128`$, and an illustrative mapped dimension $`r=128`$.

The dimensions become concrete at the final position $`t=8192`$:

| Step | Input shapes | Output shape |
|---|---|---|
| Full: QK scores | 1×128 · 128×8192 | 1×8192 |
| Full: softmax | 1×8192 | 1×8192 |
| Full: weighted V | 1×8192 · 8192×128 | 1×128 |
| Linear: map Q and K | each 128×1 | each 128×1 (illustrative r) |
| Linear: KV outer product | 128×1 · 1×128 | 128×128 |
| Linear: update S | 128×128 + 128×128 | 128×128 |
| Linear: update z | 128×1 + 128×1 | 128×1 |
| Linear: numerator | 1×128 · 128×128 | 1×128 |
| Linear: denominator | 1×128 · 128×1 | 1×1 |
| Linear: divide | 1×128 / scalar | 1×128 |

The two paths return the same output shape, but only the full-attention path contains a growing token axis of length 8192 at decode time.

**Full attention, causal prefill:**

```math
\begin{aligned}
\text{allowed pairs}
&=\frac{8192(8193)}2=33{,}558{,}528,\\
C_{\mathrm{full,prefill}}
&=511(33{,}558{,}528)-8192(128)\\
&=17{,}147{,}359{,}232.
\end{aligned}
```

**Linear attention, recurrent prefill:**

```math
\begin{aligned}
C_{\mathrm{linear,step}}
&=4(128)(128)+3(128)-1\\
&=65{,}919,\\
C_{\mathrm{linear,prefill}}
&=8192(65{,}919)=540{,}008{,}448.
\end{aligned}
```

**Full attention, one decode step at position 8192:**

```math
C_{\mathrm{full}}(8192)
=4(8192)(128)-8192-128
=4{,}185{,}984.
```

Linear attention still requires only 65,919 scalar arithmetic operations under the stated counting rules.

| Workload | Full attention (main dot products) | Linear attention (state update and query) | Full / Linear |
|---|---:|---:|---:|
| Causal prefill | 17.147 G | 0.540 G | 31.75x |
| One decode step | 4.186 M | 65,919 | 63.50x |

These are illustrative arithmetic counts, not wall-clock speedups. Full softmax's extra operations and linear attention's feature-map evaluation are excluded; memory access, kernel launch costs and GPU utilization also matter.

The choice $`r=128`$ is illustrative, not the actual dimension of the second-order Taylor mapping for $`d=128`$. That explicit mapping would have

```math
r=1+d+\frac{d(d+1)}2=8385,
```

which can erase the arithmetic advantage at this sequence length.

### 6.4 Derive the history-cache size

Full attention stores $`N`$ key vectors and $`N`$ value vectors per head:

```math
M_{\mathrm{full}}=2Nd\quad\text{elements}.
```

Linear attention stores one $`r\times d`$ state and one length-$`r`$ normalization vector:

```math
M_{\mathrm{linear}}=rd+r\quad\text{elements}.
```

At two bytes per element (FP16), the same example gives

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

The capacity ratio is about 127x. If the recurrent state instead uses FP32 (four bytes per element), it occupies 64.5 KiB and the ratio drops to about 63.5x.

### 6.5 Complexity summary

| Attention mechanism | Prefill arithmetic | Per-token decode arithmetic | History state per head |
|---|---|---|---|
| Full softmax | $`O(N^2d)`$ | $`O(Nd)`$ | $`O(Nd)`$ |
| Classical kernel linear attention | $`O(Nrd)`$ | $`O(rd)`$ | $`O(rd+r)`$ |

This comparison excludes feature-map evaluation, model projections, temporary buffers, and implementation-dependent costs. The linear scaling assumes fixed $`r`$ and $`d`$.

For inference infrastructure, this changes what needs to be cached: individual KV blocks versus recurrent state checkpoints. Arbitrary prefix reuse may still require many checkpoints, and hybrid models may retain full-attention layers with conventional KV caches.

## 7. The real trade-off

Taylor expansion is a pedagogical example, not a claim about the historical origin of linear attention. Linear Transformers use an alternative feature map such as ELU + 1; Performers use positive orthogonal random features to approximate the softmax kernel.

The engineering question is how to keep $`r`$ small while maintaining sufficient expressivity, approximation quality (where relevant), and numerical stability. A fixed-size state cannot in general reconstruct arbitrary historical KV pairs. Increasing $`r`$ also increases compute and state storage, potentially eroding the efficiency advantage.

The central insight is not that softmax can be rearranged without modification. It is that a separable similarity kernel permits reassociation and query-independent accumulation.

## References

- Katharopoulos et al. [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://proceedings.mlr.press/v119/katharopoulos20a.html), ICML 2020.
- Choromanski et al. [Rethinking Attention with Performers](https://arxiv.org/abs/2009.14794), ICLR 2021 (preprint 2020).
