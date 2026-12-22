# Gnome: Gauss-Newton Optimizer via Matrix Eigen-decomposition

Gnome is a PyTorch optimizer that takes a damped, diagonal generalized Gauss–Newton (GGN) step in a [SOAP](https://arxiv.org/abs/2409.11321)-style Kronecker basis. It estimates curvature with an auxiliary backward pass, controls step size with a per-tensor RMS trust region, and transports its moving averages when the basis changes.

## 1. Background: SOAP in one paragraph

For a weight matrix $W\in\mathbb R^{m\times n}$ with loss gradient $G_t$, SOAP tracks exponential moving averages (EMAs) of two matrices.

$$
L_t=\beta L_{t-1}+(1-\beta)G_tG_t^\top,\qquad
R_t=\beta R_{t-1}+(1-\beta)G_t^\top G_t.
$$

SOAP periodically refreshes their eigenbases $Q_L,Q_R$, rotates the gradient to $\widetilde G_t=Q_L^\top G_t Q_R$, runs Adam in those coordinates, and rotates the update back. This requires bases of sizes $m\times m$ and $n\times n$ for a parameter block with $mn$ entries.

## 2. From SOAP to Gnome: three changes

**(a) Estimate curvature from an auxiliary batch.** Gnome builds a scalar surrogate $S$ from the model outputs and random probes (§4). Let $G_s=\nabla_W S$ and $g_s=\operatorname{vec}(G_s)$. For a fixed auxiliary forward pass, the expected outer product over probes is the GGN block $H_W$ for $W$.

$$
\mathbb E[g_sg_s^\top]=H_W.
$$

Gnome updates the two factor EMAs using $G_sG_s^\top$ and $G_s^\top G_s$. Their expectations are **partial traces** of $H_W$. Each sums over one matrix axis.

$$
\begin{aligned}
\mathbb E[(G_sG_s^\top)_{ia}] &= \sum_j (H_W)_{(i,j),(a,j)},\\
\mathbb E[(G_s^\top G_s)_{jb}] &= \sum_i (H_W)_{(i,j),(i,b)}.
\end{aligned}
$$

These smaller matrices define the rotation. Their Kronecker product generally differs from $H_W$. With `use_soap_basis=True`, Gnome builds the basis from the main gradient and still uses the surrogate to estimate diagonal curvature.

**(b) Take a damped diagonal step with an RMS trust region.** In the rotated basis, let $\hat m$ be the bias-corrected EMA of the main gradient and $\hat v$ the bias-corrected EMA of the squared surrogate gradient. Gnome divides by curvature directly, giving the proposed direction

$$
d_i(\lambda)=\frac{\hat m_i}{\hat v_i+\lambda}.
$$

For a tensor with $P$ scalar entries and `trust_radius` $c$, the target is

$$
\|d(\lambda)\|_2\le T=c\sqrt P
\quad\Longleftrightarrow\quad
\sqrt{\frac1P\sum_i d_i(\lambda)^2}\le c.
$$

At fixed $c$, the budget depends only on tensor size. The goal is the smallest $\lambda\ge\varepsilon$ satisfying this bound, where $\varepsilon$ is `eps`. If the step at $\varepsilon$ is too large, the target solves $\|d(\lambda)\|_2=T$.

Gnome approximates this solution with three Newton iterations on $1/T-1/\|d(\lambda)\|_2$ (Hebden's method). It brackets the solution using the smallest and largest entries of $\hat v$ and warm-starts from the previous damping when available. After three iterations the step can still exceed the target. Setting `trust_radius=None` skips the solve and uses $\lambda=\varepsilon$.

Gnome always clamps each rotated coordinate to `[-1, 1]`, then rotates back. Clamping can only reduce the norm, and the orthonormal rotation preserves it. At learning rate $\eta$, the target RMS change is $\eta c$ before decoupled weight decay.

**(c) Transport the moving averages when the basis changes.** Write $A=Q_{L,\mathrm{new}}^\top Q_{L,\mathrm{old}}$ and $B=Q_{R,\mathrm{old}}^\top Q_{R,\mathrm{new}}$. Gnome transports the gradient EMA $M$ exactly and the diagonal curvature EMA $V$ using squared overlaps.

$$
M_{\mathrm{new}}=AM_{\mathrm{old}}B,\qquad
V_{\mathrm{new}}=A^{\odot 2}V_{\mathrm{old}}B^{\odot 2}.
$$

Here $\odot 2$ denotes elementwise squaring. The curvature transport preserves nonnegativity and total diagonal mass. Section 6.3 derives the approximation and its error bound.

## 3. The GGN matrix

For model output $\hat y=f(\theta;x)$ and loss $\ell(\hat y,y)$, let $J=\partial\hat y/\partial\theta$ and $H_y=\nabla_{\hat y}^2\ell$. The chain rule gives the per-sample parameter Hessian.

$$
\nabla_\theta^2\ell
= \underbrace{J^\top H_y J}_{\text{GGN}}
+ \sum_i \frac{\partial\ell}{\partial\hat y_i}\nabla_\theta^2 f_i.
$$

The second term vanishes for a model linear in $\theta$ or when the output gradient is zero, as at an exact MSE fit. For a convex output loss, $J^\top H_y J$ is positive semidefinite. Averaging it over data gives the population GGN.

A full damped Gauss–Newton step solves $(H_{\mathrm{GGN}}+\lambda I)d=\nabla_\theta L$ and subtracts the resulting direction. Gnome approximates this solve using diagonal curvature within each rotated parameter block.

## 4. The surrogate function: principle

For each of $K$ auxiliary samples, choose a factor $A_k$ with $A_kA_k^\top=H_{y,k}$. Draw independent zero-mean probes $R_k$ with $\mathbb E[R_kR_k^\top]=I$. Independent Rademacher signs or standard Gaussian entries suffice. Gnome uses Rademacher signs for its factor-based estimators. The Fisher-sampling variant in §5.3 produces a probe with the same required output covariance directly.

Define $v_k=A_kR_k$ and **detach** it before forming the surrogate. Although $A_k$ can depend on the prediction, the backward pass treats the probe as constant.

$$
S=\frac1{\sqrt K}\sum_{k=1}^K\hat y_k^\top\operatorname{detach}(v_k),
\qquad
g_s=\nabla_\theta S=\frac1{\sqrt K}\sum_{k=1}^K J_k^\top v_k.
$$

The probes satisfy $\mathbb E[v_kv_k^\top]=H_{y,k}$. Cross-sample terms vanish in expectation because the probes are independent and centered. For a fixed batch and forward pass, this gives

$$
\mathbb E[g_sg_s^\top]
=\frac1K\sum_{k=1}^K J_k^\top H_{y,k}J_k.
$$

This is the auxiliary batch GGN. Computing the surrogate gradient requires a vector–Jacobian product through the model, with no differentiation through the Hessian factor.

**What batch size changes.** For independent samples from the data distribution and a samplewise model, $\mathbb E[g_s]=0$ and $\operatorname{Cov}(g_s)$ equals the population GGN for every $K$. Increasing the auxiliary batch size generally helps when curvature varies substantially across training examples, as is common in deep learning.

More precisely, the total variance of $g_sg_s^\top$ decreases with $K$ when the per-sample surrogate gradient has positive excess kurtosis relative to a Gaussian with matching covariance. Negative excess kurtosis reverses this relationship. In either case, a single surrogate retains a nonzero variance floor as $K$ grows. See [variance.md](variance.md) for the derivation.

## 5. Per-loss surrogate constructions

### 5.1 MSE (regression)

Gnome sums squared errors over output coordinates and averages over the main batch. The per-sample loss $\ell=\|\hat y-y\|_2^2$ has $H_y=2I$. For $D$ outputs, draw independent signs $R\in\{-1,1\}^{K\times D}$. Then

$$
S_{\mathrm{MSE}}=\sqrt{\frac2K}\sum_k \hat y_k^\top R_k,\qquad
\mathbb E[g_sg_s^\top]=\frac2K\sum_k J_k^\top J_k.
$$

Averaging over output coordinates as well would introduce an additional factor of $1/D$ in both the loss and its curvature.

### 5.2 BCE (binary cross-entropy with logits)

For `loss='bce_hutchinson'`, Gnome sums binary cross-entropies over output coordinates and averages over the batch. Let $p_i=\sigma(z_i)$ for each logit $z_i$. The derivatives are

$$
\frac{\partial\ell}{\partial z_i}=p_i-y_i,\qquad
H_y=\operatorname{diag}(p\odot(1-p)).
$$

Use $v=\sqrt{p\odot(1-p)}\odot R$ in §4. Detaching $v$ prevents extra product-rule terms from differentiating through $p$. A single binary logit is equivalent to the logit difference in a two-class softmax.

### 5.3 CCE (categorical cross-entropy)

Both CCE modes use mean cross-entropy on the main batch. For logits $z$ and probabilities $p=\operatorname{softmax}(z)$, the per-sample Hessian is

$$
H_y=\operatorname{diag}(p)-pp^\top.
$$

**Fisher sampling (`loss='cce'`).** Draw an independent label $\tilde y_k\sim\operatorname{Categorical}(p_k)$ for each sample and form $S=K^{-1/2}\sum_k\operatorname{CE}(z_k,\tilde y_k)$. Each sampled logit gradient $v=p-e_{\tilde y}$ has mean zero and

$$
\mathbb E[vv^\top]=\operatorname{Cov}(e_{\tilde y})=\operatorname{diag}(p)-pp^\top.
$$

**Rademacher probes (`loss='cce_hutchinson'`).** Let $s=\sqrt p$ elementwise. Since $s^\top s=1$, the projector $I-ss^\top$ is symmetric and idempotent. Thus

$$
A=\operatorname{diag}(s)(I-ss^\top),\qquad
AA^\top=\operatorname{diag}(s)(I-ss^\top)\operatorname{diag}(s)
=\operatorname{diag}(p)-pp^\top.
$$

Draw independent signs per sample and class. Apply the factor in linear time using $v=AR=s\odot R-p(s^\top R)$, then use the detached probe in §4.

Both modes estimate the same GGN. Their relative variance depends on the probabilities and Jacobian. Reusing a probe across samples can bias the estimate by introducing cross-sample terms.

**BatchNorm.** With training-mode BatchNorm, each output Jacobian depends on the whole batch. The §4 identity still holds for that batch because the loss separates over outputs. Changing the batch size or composition can change the GGN being estimated.

### 5.4 Smoothed relative L2

`loss='relative_l2'` uses a dimensionless threshold
`relative_l2_smoothing = tau > 0` (default `1e-4`), independent of optimizer
`eps`. For each sample, flatten all non-batch output dimensions and define
$a=\|y\|_2$, $r=\hat y-y$, $u=r/a$, and
$h=\sqrt{u^\top u+\tau^2}$. The main loss averages

$$
\ell=h-\tau=\frac{u^\top u}{h+\tau}
$$

over samples. This is a smooth approximation to ordinary relative L2,
with zero loss and gradient at an exact fit. The implementation uses the
rationalized expression to avoid cancellation near zero. Every target must
have a finite, nonzero norm; a zero target makes relative error undefined.

The output Hessian and its square-root action on an independent Rademacher
probe $z$ are

$$
H=\frac{1}{a^2h}\left(I-\frac{uu^\top}{h^2}\right),
\qquad
Az=\frac{1}{a\sqrt h}
\left(z-\frac{u(u^\top z)}{h(h+\tau)}\right).
$$

This factor satisfies $AA^\top=H$ even at $r=0$, where
$H=I/(a^2\tau)$. It needs only linear output-space work and storage despite
the dense Hessian. Construct the scalar surrogate as
$S=K^{-1/2}\sum_k\hat y_k^\top\operatorname{detach}(A_kz_k)$,
using actual auxiliary targets, independent probes, and the same global
normalization under partitioning. Its gradient outer product is an unbiased
GGN estimator for the **smoothed** training objective, not the unsmoothed
norm. Ordinary unsmoothed relative L2 remains the evaluation metric in Darcy.

## 6. The full step

Each closure returns `(prediction, target)`. The auxiliary batch can be sampled separately or drawn from the main batch.

1. **Main gradient.** Evaluate the main loss (§5) and compute its gradient with `torch.autograd.grad`. For a list of main closures, average losses and gradients weighted by each micro-batch's first dimension. This reproduces a concatenated batch for samplewise computations with the same per-sample weighting. If `max_grad_norm` is set, clip the global norm of the accumulated main gradient.
2. **Auxiliary gradient.** Run the auxiliary closure once and differentiate the surrogate. Multiple partitions share one forward pass and one batched backward (§6.2). The main and auxiliary passes release their graphs independently. Gradient clipping applies only to the main gradient.
3. **Parameter update.** Skip tensors without a main gradient. On the first step for each participating tensor, initialize the factor EMAs, compute the initial basis by eigendecomposition, and skip the update and weight decay. On later steps, use the procedure below.

For a matrix, project both gradients into the current basis with $\widetilde G=Q_L^\top G Q_R$. With a single surrogate and default normalization, the bias-corrected moments are computed as follows.

$$
\begin{aligned}
M_t &= \beta_1 M_{t-1}+(1-\beta_1)\widetilde G_{\mathrm{main}},&
\hat m &= M_t/(1-\beta_1^t),\\
V_t &= \beta_2 V_{t-1}+(1-\beta_2)\widetilde G_s^{\odot 2},&
\hat v &= V_t/(1-\beta_2^t).
\end{aligned}
$$

Here $t$ counts updates for this tensor after initialization. Choose damping as in §2(b), clamp the rotated direction elementwise, and rotate back. With learning rate $\eta$ and decoupled weight decay $w$, the update is

$$
D=Q_L\,\operatorname{clip}\!\left(\frac{\hat m}{\hat v+\lambda},-1,1\right)Q_R^\top,
\qquad W\leftarrow (1-\eta w)(W-\eta D).
$$

Finally, update the Kronecker factor EMAs with `shampoo_beta` using the gradients from this step. Every `precondition_frequency` updates, refresh the bases with one subspace iteration and QR, then transport both moments (§6.3). The new basis takes effect on the next step.

### 6.1 The `norm_free` option

By default, the squared surrogate enters the curvature EMA at its original scale. With `norm_free=True`, Gnome first sums the squared rotated gradients across partitions into $C$, then updates the EMA using $C/\max(\|C\|_F,10^{-30})$ per tensor. This keeps large past contributions from dominating when curvature shrinks. It discards absolute curvature scale, so the EMA no longer estimates the GGN diagonal in its original units. The learning rate may need retuning.

### 6.2 Partitioned surrogates: compute versus variance

`opt.step(main_closure, aux_closure, surrogate_partition_sizes=[n_1, n_2, ...])`
partitions the auxiliary output into contiguous slices along its first axis.
The sizes must be positive integers with $\sum_j n_j=K$, the total auxiliary
batch size. Omitting the argument is equivalent to `[K]`.

For partition $I_j$, sum the per-sample surrogate terms $s_k$ from §5 with the same global normalization.

$$
S_j = \frac{1}{\sqrt K}\sum_{k\in I_j}s_k,
\qquad g_j=\nabla_\theta S_j.
$$

A locally normalized surrogate
would need an additional factor $\sqrt{n_j/K}$. The original surrogate gradient
is $\sum_j g_j$, so its outer product includes cross terms $g_jg_l^\top$.
Independent zero-mean probes make those cross terms vanish in expectation.
Partitioning removes them on every step by using

$$
\widehat H=\sum_jg_jg_j^\top,
\qquad \mathbb E_R[\widehat H]=\frac1K\sum_kJ_k^\top H_{y,k}J_k.
$$

For matrix-shaped parameter gradients $G_j$, update the Kronecker factor EMAs
once from $\sum_jG_jG_j^\top$ and $\sum_jG_j^\top G_j$. Project each gradient
in the same current basis, $\widetilde G_j=Q_L^\top G_jQ_R$, and update the
curvature EMA once from $\sum_j\widetilde G_j^{\,2}$. The main-gradient momentum and the
basis-refresh schedule still advance once per logical step. With
`use_soap_basis=True`, only the curvature EMA uses the partitioned contributions;
the basis factors still use the main gradient. With `norm_free=True`, normalize
the summed squared contribution once, preserving relative partition weights.

For the already-scaled PINN vector from `stack_residuals`, partition sizes are
the auxiliary blocks' element counts, such as `[n_pde, n_ic, n_bc]`. Combining
the global normalization with the block scaling in §8 gives
$S_j=\sqrt{2\lambda_j/n_j}\,r_j^\top R_j$ for raw residual block $r_j$.
Thus unequal block sizes keep their intended loss weights. A block with multiple
output components contributes all of its elements to its partition size.

There is one auxiliary forward. For multiple partitions, stack the scalar
surrogates into a vector and call `torch.autograd.grad` with identity seeds and
`is_grads_batched=True`. PyTorch's vmap backend batches the vector-Jacobian
products, returning gradients shaped `[num_partitions, *parameter.shape]`.
The partition axis is kept separate through curvature accumulation. A single
partition uses ordinary `autograd.grad` without vmap overhead. The auxiliary
graph is released by the gradient call, and the separate parameter gradients
are stored until the update. Finer partitions remove more cross-partition noise
at the cost of more backward work and gradient storage. Sizes are supplied per
step, can vary with the auxiliary batch, and are not optimizer checkpoint state.

### 6.3 Squared-overlap transport

Let $M_{\mathrm{old}}$ and $V_{\mathrm{old}}$ denote the stored, uncorrected
gradient and diagonal curvature EMAs (`grad_m` and `gnd_m`)
immediately before a basis refresh. For a matrix-shaped parameter, define

$$
A=Q_{L,\mathrm{new}}^\top Q_{L,\mathrm{old}},
\qquad
B=Q_{R,\mathrm{old}}^\top Q_{R,\mathrm{new}}.
$$

A historical gradient with old coordinates $X$ has new coordinates $AXB$.
The first moment therefore has an exact linear change of basis:

$$
M_{\mathrm{new}} = A M_{\mathrm{old}} B.
$$

For the second moment, retain only its diagonal in the old basis. The resulting
**squared-overlap transport** is

$$
\boxed{V_{\mathrm{new}} = A^{\odot 2} V_{\mathrm{old}} B^{\odot 2}},
\qquad
(V_{\mathrm{new}})_{ij}
=\sum_{a,b} A_{ia}^{\,2}(V_{\mathrm{old}})_{ab}B_{bj}^{\,2}.
$$

Here $\odot 2$ is elementwise squaring. Applying the unsquared overlaps to $V$
would treat second moments as vector coordinates and could produce negative
curvature estimates. The squared overlaps give the diagonal of the transformed
diagonal second-moment model instead.

**Approximation and exact cases.** Using column-major vectorization, let
$T=B^\top\otimes A$ and
$D=\operatorname{Diag}(\operatorname{vec}V_{\mathrm{old}})$.
The formula above computes $\operatorname{diag}(TDT^\top)$ without forming
either full matrix. If the stored diagonal equals the diagonal of the historical
second-moment matrix $C$, write $C=D+E$, with $E$ its omitted off-diagonal
part. The exact new diagonal also
contains $\operatorname{diag}(TET^\top)$. The transport is exact for signed
permutations, or whenever that historical second-moment matrix is diagonal in
the old basis.

For a single transport with $D=\operatorname{Diag}(\operatorname{diag}C)$,
orthogonality gives the absolute-error bound

$$
\left\|\operatorname{diag}(TCT^\top)
      -\operatorname{diag}(TDT^\top)\right\|_2
\leq \|E\|_F.
$$

Thus small historical off-diagonal mass makes the local transport error small.
The relevant matrix is the historical second moment represented by the EMA;
the instantaneous GGN being nearly diagonal alone does not establish this
condition. Repeated transports discard newly introduced off-diagonal terms,
so approximation error can accumulate and diagonal statistics can become
smoother. The bound above does not include error already present in the stored
diagonal.

**Preserved properties.** Squared orthogonal overlap matrices are doubly
stochastic. Consequently, for nonnegative $V_{\mathrm{old}}$,

$$
V_{\mathrm{new}}\geq 0,
\qquad
\sum_{i,j}(V_{\mathrm{new}})_{ij}
=\sum_{i,j}(V_{\mathrm{old}})_{ij},
$$

up to numerical roundoff. Eigenvalue reordering is already included in the
overlaps, so there is no additional permutation of $V$. Eigenvector sign flips
cancel under squaring. Preservation of total diagonal mass does not imply
preservation of individual diagonal entries or of the full covariance.

**Tensor implementation and timing.** Along each preconditioned tensor axis
$k$, form $C_k=Q_{k,\mathrm{new}}^\top Q_{k,\mathrm{old}}$. Contract that axis
of `grad_m` with $C_k$ and of `gnd_m` with $C_k^{\odot 2}$.
For the right axis of a matrix, $C_R=B^\top$, so the axis contraction is exactly
right multiplication by $B^{\odot 2}$ in the boxed formula. Merged dimensions
are handled in their grouped layout and restored afterward; unpreconditioned
axes are left unchanged. The matrix case adds two overlap products and two
matrix multiplications for the curvature transport, plus the first-moment
transport, without storing historical gradients or a full covariance.

The implementation applies this transformation at the end of each scheduled
basis refresh, after incorporating the current gradient and surrogate in the
old basis and applying the current parameter update. The next step projects
its gradients into the new basis and incorporates them into the transported
EMAs. Transport preserves the EMA step count and does not apply extra decay;
the usual bias-correction factors remain in use. With residual partitioning,
transport the single aggregate curvature EMA once per refresh.

**Configuration.** The default is `Gnome(..., basis_transport="overlap")`. The retained
`basis_transport="soap"` option provides the previous permutation-only
curvature handling and momentum projection for ablations. It is independent of
`use_soap_basis`, which selects the source of the Kronecker factors.
The selected transport mode is stored per parameter group in checkpoints.

## 7. Why divide by curvature?

For a fixed orthonormal basis $Q$ and a fresh surrogate probe, the expected squared coordinate is exactly the corresponding diagonal entry of the rotated batch GGN.

$$
\mathbb E[(Q^\top g_s)_i^2]=(Q^\top H_{\mathrm{GGN}} Q)_{ii}.
$$

This identity holds even when the rotated GGN has large off-diagonal entries. The **diagonal approximation** enters when Gnome ignores those entries in the solve. With `norm_free=False`, slowly varying curvature, and small transport error, $\hat v$ tracks the rotated diagonal. Dividing by $\hat v+\lambda$ gives a damped diagonal Gauss–Newton direction with momentum.

For MSE with residual $r=\hat y-y$, the per-sample gradient is $2J^\top r$ and the GGN is $2J^\top J$. As the residual $r$ approaches zero with bounded $J$, the gradient shrinks. In linear regression, $J$ stays fixed, so curvature stays constant while the update can decay at a fixed learning rate.

## 8. Multi-block losses (PINNs)

A PINN can combine PDE, boundary, initial-condition, and data residuals in a weighted sum of mean squares. Let $r_j$ contain $N_j$ scalar residuals, $\lambda_j\ge 0$ be its weight, and $N=\sum_j N_j$. `gnome.stack_residuals` flattens each block, multiplies it by $\alpha_j=\sqrt{\lambda_j N/N_j}$, and concatenates the results. Using this vector with a zero target gives

$$
\frac1N\sum_j\|\alpha_j r_j\|_2^2
=\sum_j\frac{\lambda_j}{N_j}\|r_j\|_2^2.
$$

For the auxiliary blocks, let $J_j=\partial r_j/\partial\theta$. The MSE surrogate in §5.1 gives

$$
g_s=\sum_j\sqrt{\frac{2\lambda_j}{N_j}}\,J_j^\top R_j,\qquad
\mathbb E[g_sg_s^\top]=\sum_j\frac{2\lambda_j}{N_j}J_j^\top J_j.
$$

With one surrogate, independent signs make cross-block terms vanish in expectation. With one partition per block, Gnome removes them on every step (§6.2). Stacking preserves the autograd graph through input derivatives such as $u_t$ and $u_{xx}$ built with `create_graph=True`.

## 9. Scope

- **Block weights.** `stack_residuals` uses the weights supplied by the caller and defaults to equal weights. The optimizer does not adapt them.
- **Other losses.** The surrogate construction needs a centered output probe with covariance $H_y$. An analytic factor is one way to obtain it. Fisher sampling in §5.3 illustrates another.
