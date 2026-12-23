# Trust Regions Through One Lens: Function-Space Displacement

*Companion discussion to `method.md` §2(b), "l2 trust region."*

Gnome imposes per-tensor trust budgets

$$
T =
\begin{cases}
c\sqrt{N}, & \text{CCE}, \\
c\sqrt{\|W\|_2^2 + 1}, & \text{MSE},
\end{cases}
$$

where $N = \operatorname{numel}(W)$ and $c$ is `trust_radius`. This note argues the two rules are one rule viewed through a single lens:

> **The trust region is the pullback of a function-space trust region. CCE's is absolute because softmax has a dimensionless natural unit; MSE's is relative because MSE is homogeneous under output rescaling.**

Equivalently, in RMS form: $T = c\sqrt{N}\,\sigma_W$, where $\sigma_W$ is the characteristic scale of the function output in its natural units — $\sigma_W = \sqrt{\operatorname{mean}(W^2) + 1/N}$ for MSE, $\sigma_W = 1$ for CCE.

---

## 1. What "pullback" means

The model defines a map $f : \theta \mapsto \hat y$, and a small parameter change induces $\Delta \hat y \approx J_\theta\, \Delta\theta$. The trust region conceptually lives in **function space** — "don't move the model's outputs too far" — but the optimizer acts on parameters. The admissible parameter updates are those whose induced function change lies in the allowed set:

$$
\{\Delta\theta : J_\theta\, \Delta\theta \in \text{ball of radius } \rho\}.
$$

That transported constraint is the *pullback* of the function-space ball through the Jacobian. The loss geometry decides what "too far" means in function space; the pullback expresses it in weight-space coordinates.

Two distinct basis-change mechanisms are involved, and they should not be conflated:

- The $Q_L, Q_R$ rotation is **orthonormal**, so $\|\Delta\theta\|_2 = \|\Delta\tilde\theta\|_2$ exactly. The trust region may be imposed in the rotated basis without distortion.
- The $J_\theta$ pullback (parameter space $\to$ function space) is **approximate**: Gnome never forms $J$ for the trust region. The pullback is a derivation lens explaining why the parameter-space radius $T$ has the right units and scaling, given normalization conventions.

## 2. The scaling symmetry argument (why MSE is relative, CCE absolute)

**MSE has a scaling symmetry.** Rescale targets $y \to \alpha y$: the optimal function rescales, the solution weights rescale $W \to \alpha W$, and the optimization problem is unchanged in form. A well-posed optimizer should be equivariant under this — the same run with targets in meters or millimeters should be the same trajectory up to scale. That forces the step budget to scale with $\|W\|$. A fixed budget would make the relative move shrink as the problem is scaled up. A relative budget vanishes at $W = 0$, where movement is still required, hence the floor: $\sqrt{\|W\|_2^2 + 1}$ is a soft-max between a relative budget and an absolute floor.

**CCE has a natural unit and no scaling symmetry.** Rescaling $W \to \alpha W$ *changes the problem*: logits sharpen, $p$ changes, curvature $H_y = \operatorname{diag}(p) - pp^\top$ changes. There is nothing for a budget to be relative to. But logit space has an intrinsic unit — the nat — and $H_y \preceq \tfrac14 I$ is bounded, so a fixed displacement budget in logit space is the natural trust region. With normalization-convention activations at $O(1)$, absolute logit displacement pulls back to absolute parameter norm.

### Supporting arguments

1. **Structural curvature degeneracy.** Softmax shift-invariance gives $H_y \mathbf{1} = 0$ exactly: the CCE GGN is always rank-deficient along the logit-shift direction, and the Newton step is uncontrolled there. That runaway lives in logit nats, so only a scale-independent absolute budget controls it. MSE's $H_y = 2I$ never degenerates structurally; its unreliable-curvature regime is early training / small $\|W\|$, which the $+1$ floor covers. Each budget protects against that loss's actual failure mode.

2. **Newton scaling.** For MSE, curvature $2J^\top J$ grows with $\|W\|$ (near-linear behavior $J \sim \|W\|$), so the unconstrained Newton step $\hat m/\hat v$ shrinks like $1/\|W\|$ as output scale grows. A budget $\propto \|W\|$ neutralizes this, so the *constraint activation* — the distance from quadratic-model validity at which the trust region binds — is scale-invariant. For CCE, curvature instead collapses as the model becomes confident ($p(1-p) \to 0$); the absolute budget caps how far curvature collapse can inflate the step.

3. **Trust-region validity.** The purpose of a trust region is to stay within the regime where the local quadratic model is trusted. Two error sources compete: (a) the function-space Hessian $H_y$ varies as outputs move; (b) the parameter-to-function map is nonlinear. MSE has a constant function-space Hessian, so only (b) matters, and for homogeneous $f$ it demands a *relative* budget. CCE has curved function-space geometry — logits moving a few nats change $H_y$ substantially — so (a) dominates and demands an *absolute* budget in nat units.

## 3. The pullback computation

Take one tensor $W \in \mathbb{R}^{m \times n}$ with input activations $x$, under the normalization convention LayerNorm/GroupNorm actually provides: unit-variance, roughly uncorrelated inputs,

$$
\Psi = \mathbb{E}[x x^\top] \approx I_n .
$$

For a weight perturbation,

$$
\mathbb{E}_x \|\Delta W\, x\|^2 \;=\; \operatorname{tr}(\Delta W\, \Psi\, \Delta W^\top) \;\approx\; \|\Delta W\|_F^2 \;=\; \|\Delta W\|_2^2 .
$$

With unit-scale activations, the Frobenius norm of the weight change *is* (in expectation over inputs) the function displacement. The pullback of a function-space ball is a parameter-space ball of the same radius, and Gnome's $\|\Delta\theta\|_2 \le T$ *is* a function-space trust region up to the $O(1)$ convention. The shape of $T$ is then supplied by the loss:

**MSE — relative ball pulls back exactly.** Current output scale satisfies $\mathbb{E}_x \|Wx\|^2 = \|W\|_F^2$, so relative function displacement equals relative parameter displacement:

$$
\frac{\|\Delta W\|}{\|W\|} \le c \quad\Longleftrightarrow\quad \|\Delta W\| \le c\|W\|.
$$

This is the MSE rule (plus the floor). It is *convention-free*: the activation scale appears in numerator and denominator and cancels. The $\|W\|$ scaling is Jacobian-invariant.

**CCE — absolute ball pulls back in shape, not in constant.** The ball $\|\Delta z\| \le \rho$ (nats) pulls back to constant $T$, with no $\|W\|$ dependence. But the exact spread of a constant over $N$ coordinates is bookkeeping: $T = c\sqrt N$ sets RMS-per-weight $= c$, whose function-space content under $\Psi \approx I_n$ is per-output-unit logit displacement $c\sqrt{n}$ — growing with fan-in. A strict fixed-nat budget would instead be $T = c\sqrt m$ (over fan-out). What the pullback lens genuinely recovers for CCE is the **constancy** (no $\|W\|$ dependence), forced by the loss geometry; the placement of $\sqrt N$ vs $\sqrt m$ vs $\sqrt n$ is fan-geometry bookkeeping absorbed into $c$ — which is only a fixed effective logit budget across tensors if different-fan-in tensors are allowed to have different effective budgets.

## 4. What the pullback lens does not supply

- **Ball shape.** Absolute vs relative comes from the loss (natural unit vs scaling symmetry), not from the pullback machinery itself.
- **Per-tensor application.** A true "don't move too far in function space" constraint is *global*, through the full network Jacobian: $\|\sum_\ell J_\ell \Delta W_\ell\| \le \rho$. Gnome bounds each tensor's own contribution, assuming contributions add incoherently. With $O(1)$ layer Jacobians from normalization, local control roughly implies global control, but the per-tensor budget is a decentralized approximation of the pullback, not the pullback itself.
- **Conventions deeper than one layer.** The derivation is exact for a single normalized linear layer with $\Psi \approx I$. In deep networks, cascaded Jacobians, residual branches, and depth-dependent activation scales modify constants; $c$ absorbs them only if the architecture is genuinely unit-scaled throughout.

## 5. Falsifiable consequence

Instrument per-layer logit displacement $\|\Delta W_\ell\, x\|$ during a run. If the $\sqrt N$ convention is the right bookkeeping, per-unit logit displacement should grow like $\sqrt{\text{fan-in}}$ across layers. If the effective logit budget turns out roughly flat across layers instead, something in the empirical setup is implicitly canceling the fan-in factor, and the natural formula has a $\sqrt m$ hiding in it.

## 6. Summary

| | CCE | MSE |
|---|---|---|
| Loss symmetry | Scale-asymmetric; intrinsic unit (nat) | Scale-symmetric ($y \to \alpha y$); no intrinsic unit |
| Function-space ball | Absolute: $\|\Delta z\| \le \rho$ nats | Relative: $\|\Delta \hat y\| \le c\|\hat y\|$ |
| Pulled-back budget | Constant $\propto \sqrt N$ (shape exact, constant convention-dependent) | $\propto \sqrt{\|W\|_2^2 + 1}$ (exact, convention-free) |
| Dominant quadratic-model error | $H_y$ varies with logits | Nonlinearity of $f$ (homogeneous) |
| Structural safeguard | $H_y$ null direction ($H_y\mathbf{1}=0$) needs absolute cap | Floor $+1$ covers relative budget degenerating at $W=0$ |

The unifying statement: **the trust region bounds function-space displacement, measured in the loss's own natural units; $\sqrt N$ and $\|W\|$ are what those budgets look like in weight-space coordinates under activation-normalization conventions.**
