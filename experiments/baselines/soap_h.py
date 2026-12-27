"""Single-device SOAP-H for Modded NanoGPT Track 3, submission #27.

Adapted from KellerJordan/modded-nanogpt, records/track_3_optimization/results/
20260518_soaph/SOAPH_run1.txt (MIT, see transformers/modded_nanogpt_reference/LICENSE).
"""

import torch


def _initial_basis(gram):
    # Use CPU LAPACK for the decompositions on Apple Silicon.
    matrix = gram.cpu() if gram.is_mps else gram
    matrix = (matrix + matrix.T) * 0.5
    matrix.diagonal().add_(1e-30)
    try:
        _, vectors = torch.linalg.eigh(matrix)
    except RuntimeError:
        _, vectors = torch.linalg.eigh(matrix.double())
    return vectors.flip(1).contiguous().to(gram)


def _refresh(factor, basis):
    power = factor @ basis
    q, _ = torch.linalg.qr(power.cpu() if power.is_mps else power)
    basis.copy_(q)


class SOAPH(torch.optim.Optimizer):
    """SOAP-H on FP32 hidden matrices with summed token gradients.

    Momentum stays in parameter coordinates. The diagonal second moment
    stays in place when the QR iteration refreshes the two bases.
    """

    def __init__(self, params, lr=0.018, momentum=0.95, ema_beta=0.90,
                 q_freq=1, eps=1e-8, hyperball_eps=1e-10):
        if not 0 <= momentum < 1 or not 0 <= ema_beta < 1:
            raise ValueError("SOAP-H decay rates must be in [0, 1)")
        if q_freq < 1 or lr <= 0 or eps <= 0 or hyperball_eps <= 0:
            raise ValueError("SOAP-H requires positive q_freq, lr and epsilons")
        super().__init__(params, dict(lr=lr, momentum=momentum, ema_beta=ema_beta,
                                      q_freq=q_freq, eps=eps, hyperball_eps=hyperball_eps,
                                      hyperball=True, weight_decay=0.0))
        for group in self.param_groups:
            if any(p.ndim != 2 or p.dtype != torch.float32 for p in group["params"]):
                raise ValueError("SOAP-H requires FP32 matrices")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    self._update(p, self.state[p], group)
        return loss

    @staticmethod
    def _update(p, state, group):
        g = p.grad
        if g.is_sparse:
            raise RuntimeError("SOAP-H requires dense gradients")
        if not state:
            rows, cols = g.shape
            state.update(step=0, momentum_buffer=torch.zeros_like(g),
                         square_buffer=torch.zeros_like(g),
                         left_buffer=g.new_zeros(rows, rows), right_buffer=g.new_zeros(cols, cols),
                         Q_left=_initial_basis(g @ g.T), Q_right=_initial_basis(g.T @ g))

        state["step"] += 1
        beta = group["ema_beta"]
        left, right = state["left_buffer"], state["right_buffer"]
        left.mul_(beta).addmm_(g, g.T, alpha=1 - beta)
        right.mul_(beta).addmm_(g.T, g, alpha=1 - beta)
        moment = state["momentum_buffer"].lerp_(g, 1 - group["momentum"])

        ql, qr = state["Q_left"], state["Q_right"]
        rotated = ql.T @ g @ qr
        square = state["square_buffer"].mul_(beta).addcmul_(rotated, rotated, value=1 - beta)
        direction = (ql.T @ moment @ qr) / square.sqrt().add_(group["eps"])
        update = ql @ direction @ qr.T

        # The refreshed basis is first used on the next step.
        if state["step"] % group["q_freq"] == 0:
            _refresh(left, ql)
            _refresh(right, qr)

        radius = p.norm()
        floor = group["hyperball_eps"]
        proposal = p - group["lr"] * update * radius / update.norm().clamp_min(floor)
        p.copy_(proposal / proposal.norm().clamp_min(floor) * radius)
