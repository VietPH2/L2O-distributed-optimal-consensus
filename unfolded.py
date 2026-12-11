"""
Deep-unfolded distributed ADMM (learned optimizer) with manual reverse-mode gradients.

Layer s (agent i):
  r_i   = y_i + b_i + tau_i^s v_i - sum_j omega_ij^s (v_i - v_j)
  v_i+  = (Gam_i + tau_i^s I)^{-1} r_i
  y_i+  = y_i - sum_j kappa_ij^s (v_i+ - v_j+)
Proximal ADMM of the paper:  tau = rho*beta, omega = kappa = rho*a_ij.
Parameters are positive through softplus:  tau = softplus(th_tau), omega = a*softplus(th_om), ...
mode = 'local'  : per-agent tau, per-edge omega/kappa  (S*(N+2E) params)
mode = 'shared' : per-layer scalars                     (3S params)
"""
import numpy as np


def softplus(z):
    return np.logaddexp(0.0, z)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def inv_softplus(y):
    return np.log(np.expm1(y))


class Unfolded:
    def __init__(self, mas, S, mode='local'):
        self.mas, self.S, self.mode = mas, S, mode
        N, E = mas.N, mas.E
        if mode == 'local':
            self.shapes = dict(tau=(S, N), om=(S, E), ka=(S, E))
        else:   # 'shared' (degree-normalized tau) or 'const' (plain ADMM-like constants)
            self.shapes = dict(tau=(S, 1), om=(S, 1), ka=(S, 1))
        self.th = {k: np.zeros(s) for k, s in self.shapes.items()}

    def init_from_admm(self, rho, beta):
        if self.mode == 'shared':      # tau_i = 2 d_i * sp(th): local proximal weight rho*2d_i
            self.th['tau'][:] = inv_softplus(rho)
        else:
            self.th['tau'][:] = inv_softplus(rho * beta)
        self.th['om'][:] = inv_softplus(rho)
        self.th['ka'][:] = inv_softplus(rho)

    def params(self):
        mas = self.mas
        tau = softplus(self.th['tau']); om = softplus(self.th['om']); ka = softplus(self.th['ka'])
        if self.mode == 'shared':
            tau = tau * (2 * mas.deg)[None]
        if self.mode in ('shared', 'const'):
            if self.mode == 'const':
                tau = np.repeat(tau, mas.N, 1)
            om = np.repeat(om, mas.E, 1); ka = np.repeat(ka, mas.E, 1)
        return tau, om * mas.a[None], ka * mas.a[None]

    def n_params(self):
        return sum(v.size for v in self.th.values())

    # ------------------------------------------------------------------
    def forward(self, x, S=None, store=False, tail=None, v0=None, y0=None):
        """Run S layers (default all). tail=(n_extra, rho, beta): continue with plain ADMM."""
        mas = self.mas
        S = self.S if S is None else S
        tau, om, ka = self.params()
        b = mas.b_of_x(x)
        v = mas.v_local(x) if v0 is None else v0.copy()
        y = np.zeros_like(v) if y0 is None else y0.copy()
        traj = [v]
        cache = []
        lam, U = mas.lam, mas.U
        for s in range(S):
            r = y + b + tau[s][None, :, None] * v - mas.lap(om[s], v)
            rt = (r[..., None, :] @ U)[..., 0, :]
            den = lam[None] + tau[s][None, :, None]
            vt = rt / den
            vn = (U @ vt[..., None])[..., 0]
            yn = y - mas.lap(ka[s], vn)
            if store:
                cache.append((v, y, r, vt, den))
            v, y = vn, yn
            traj.append(v)
        if tail is not None:
            n_extra, rho, beta = tail
            for _ in range(n_extra):
                r = y + b + rho * beta * v - rho * mas.lap(mas.a, v)
                v = (U @ ((r[..., None, :] @ U)[..., 0, :] / (lam[None] + rho * beta))[..., None])[..., 0]
                y = y - rho * mas.lap(mas.a, v)
                traj.append(v)
        if store:
            self._cache = cache
        return traj, y

    # ------------------------------------------------------------------
    def loss_and_grad(self, x, weights):
        """loss = sum_s w_s log( mean_b ||v^s - v*||^2 / ||v^0 - v*||^2 )."""
        mas = self.mas
        S = self.S
        traj, _ = self.forward(x, store=True)
        vs = mas.v_star(x)
        e0 = ((traj[0] - vs) ** 2).sum((1, 2))
        Bt = x.shape[0]
        loss = 0.0
        gv_loss = [None] * (S + 1)
        for s in range(1, S + 1):
            if weights[s - 1] == 0:
                continue
            es = ((traj[s] - vs) ** 2).sum((1, 2))
            Es = np.mean(es / e0)
            loss += weights[s - 1] * np.log(Es)
            gv_loss[s] = weights[s - 1] / Es * (2.0 / Bt) * (traj[s] - vs) / e0[:, None, None]
        tau, om, ka = self.params()
        g_tau = np.zeros_like(tau); g_om = np.zeros_like(om); g_ka = np.zeros_like(ka)
        U = mas.U
        gv = np.zeros_like(traj[0]); gy = np.zeros_like(traj[0])     # grads wrt v^{S}, y^{S}
        D = mas.D
        for s in range(S - 1, -1, -1):
            v, y, r, vt, den = self._cache[s]
            vn = traj[s + 1]
            if gv_loss[s + 1] is not None:
                gv = gv + gv_loss[s + 1]
            # y+ = y - L_ka vn
            Dgy = mas.Dmul(gy)
            Dvn = mas.Dmul(vn)
            g_ka[s] = -(Dgy * Dvn).sum((0, 2))
            gv = gv - mas.lap(ka[s], gy)
            gy_prev = gy.copy()
            # vn = U diag(1/den) U' r
            gvt = (gv[..., None, :] @ U)[..., 0, :]
            gr = (U @ (gvt / den)[..., None])[..., 0]
            g_tau[s] = -(gvt * vt / den).sum((0, 2))
            # r = y + b + tau v - L_om v
            g_tau[s] += (gr * v).sum((0, 2))
            Dgr = mas.Dmul(gr)
            Dv = mas.Dmul(v)
            g_om[s] = -(Dgr * Dv).sum((0, 2))
            gv = tau[s][None, :, None] * gr - mas.lap(om[s], gr)
            gy = gy_prev + gr
        # chain rule to raw params
        grads = {}
        a = mas.a[None]
        if self.mode == 'local':
            grads['tau'] = g_tau * sigmoid(self.th['tau'])
            grads['om'] = g_om * a * sigmoid(self.th['om'])
            grads['ka'] = g_ka * a * sigmoid(self.th['ka'])
        else:
            scale = (2 * mas.deg)[None] if self.mode == 'shared' else 1.0
            grads['tau'] = (g_tau * scale).sum(1, keepdims=True) * sigmoid(self.th['tau'])
            grads['om'] = (g_om * a).sum(1, keepdims=True) * sigmoid(self.th['om'])
            grads['ka'] = (g_ka * a).sum(1, keepdims=True) * sigmoid(self.th['ka'])
        return loss, grads


class Adam:
    def __init__(self, params, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8):
        self.p = params; self.lr = lr; self.b1 = b1; self.b2 = b2; self.eps = eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, g, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        for k in self.p:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t); vh = self.v[k] / (1 - self.b2 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + self.eps)
