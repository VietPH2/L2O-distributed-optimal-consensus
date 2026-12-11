"""Quantization-aware training (straight-through) and test with quantized messages."""
import json, time, sys
import numpy as np
exec(open('run_experiments.py').read().split('# ---------------- ADMM baseline')[0])
src = open('run_experiments.py').read()
exec(src[src.index('def closed_loop('):src.index('def solver_exact')])
from unfolded import sigmoid
R = json.load(open('results.json')); best_rho = {int(k): v for k, v in R['admm']['best_rho'].items()}
X0te = sample_x0(50, np.random.default_rng(123))


class QUnfolded(Unfolded):
    """Messages quantized by a uniform quantizer of step delta in both neighbor terms; straight-through gradient."""
    delta = 0.0
    loss_kind = 'rel'

    def Q(self, v):
        return v if self.delta == 0 else self.delta * np.round(v / self.delta)

    def forward(self, x, S=None, store=False, tail=None, v0=None, y0=None):
        mas = self.mas; S = self.S if S is None else S
        tau, om, ka = self.params()
        b = mas.b_of_x(x); v = mas.v_local(x) if v0 is None else v0.copy(); y = np.zeros_like(v) if y0 is None else y0.copy()
        traj = [v]; cache = []
        for s in range(S):
            r = y + b + tau[s][None, :, None] * v - mas.lap(om[s], self.Q(v))
            vt = (r[..., None, :] @ mas.U)[..., 0, :]; den = mas.lam[None] + tau[s][None, :, None]; vt = vt / den
            vn = (mas.U @ vt[..., None])[..., 0]
            y = y - mas.lap(ka[s], self.Q(vn))
            if store: cache.append((v, None, r, vt, den))
            v = vn; traj.append(v)
        if store: self._cache = cache
        return traj, y

    def loss_and_grad(self, x, weights):
        mas = self.mas; S = self.S
        traj, _ = self.forward(x, store=True)
        vs = mas.v_star(x); e0 = ((traj[0] - vs) ** 2).sum((1, 2)); Bt = x.shape[0]
        loss = 0.0; gv_loss = [None] * (S + 1)
        for s in range(1, S + 1):
            es = ((traj[s] - vs) ** 2).sum((1, 2))
            if self.loss_kind == 'rel':      # log of the mean per-instance relative error (original loss)
                Es = np.mean(es / e0); loss += weights[s - 1] * np.log(Es)
                gv_loss[s] = weights[s - 1] / Es * (2.0 / Bt) * (traj[s] - vs) / e0[:, None, None]
            elif self.loss_kind == 'geo':    # mean of the log relative error (geometric mean)
                loss += weights[s - 1] * np.mean(np.log(es / e0))
                gv_loss[s] = weights[s - 1] / Bt * 2.0 * (traj[s] - vs) / es[:, None, None]
            else:                            # 'abs': batch-normalized absolute error, large states dominate
                Es = es.sum() / e0.sum(); loss += weights[s - 1] * np.log(Es)
                gv_loss[s] = weights[s - 1] * 2.0 * (traj[s] - vs) / es.sum()
        tau, om, ka = self.params()
        g_tau = np.zeros_like(tau); g_om = np.zeros_like(om); g_ka = np.zeros_like(ka)
        U = mas.U; gv = np.zeros_like(traj[0]); gy = np.zeros_like(traj[0])
        for s in range(S - 1, -1, -1):
            v, _, r, vt, den = self._cache[s]; vn = traj[s + 1]
            gv = gv + gv_loss[s + 1]
            g_ka[s] = -(mas.Dmul(gy) * mas.Dmul(self.Q(vn))).sum((0, 2))
            gv = gv - mas.lap(ka[s], gy)          # straight-through: dQ/dv = I
            gy_prev = gy.copy()
            gvt = (gv[..., None, :] @ U)[..., 0, :]; gr = (U @ (gvt / den)[..., None])[..., 0]
            g_tau[s] = -(gvt * vt / den).sum((0, 2)) + (gr * v).sum((0, 2))
            g_om[s] = -(mas.Dmul(gr) * mas.Dmul(self.Q(v))).sum((0, 2))
            gv = tau[s][None, :, None] * gr - mas.lap(om[s], gr)
            gy = gy_prev + gr
        a = mas.a[None]; grads = {}
        if self.mode == 'local':
            grads['tau'] = g_tau * sigmoid(self.th['tau']); grads['om'] = g_om * a * sigmoid(self.th['om']); grads['ka'] = g_ka * a * sigmoid(self.th['ka'])
        else:
            grads['tau'] = (g_tau * (2 * mas.deg)[None]).sum(1, keepdims=True) * sigmoid(self.th['tau'])
            grads['om'] = (g_om * a).sum(1, keepdims=True) * sigmoid(self.th['om']); grads['ka'] = (g_ka * a).sum(1, keepdims=True) * sigmoid(self.th['ka'])
        return loss, grads


def make(S, mode, delta, rho=None):
    net = QUnfolded(mas, S, mode); net.delta = delta; net.init_from_admm(best_rho[S] if rho is None else rho, beta); return net


def train(S, mode, delta, iters=1500, bs=64, lr=0.03, seed=0, loss_kind='rel'):
    r = np.random.default_rng(seed); net = make(S, mode, delta); net.loss_kind = loss_kind; opt = Adam(net.th, lr=lr)
    w = np.full(S, 0.5 / S); w[-1] += 1.0; t0 = time.time()
    for it in range(iters):
        L, g = net.loss_and_grad(Xtr[r.integers(0, len(Xtr), bs)], w)
        opt.step(g, lr * 0.5 * (1 + np.cos(np.pi * it / iters)) + 1e-4)
    return net, time.time() - t0


geo = lambda E: float(np.exp(np.log(E + 1e-300).mean()))
vs_te = mas.v_star(Xte)


def evaluate(net):
    tr, _ = net.forward(Xte)
    e0 = np.sqrt(((tr[0] - vs_te) ** 2).sum((1, 2))); eS = np.sqrt(((tr[-1] - vs_te) ** 2).sum((1, 2)))
    C = [closed_loop(x0, lambda x: net.forward(x[None])[0][-1][0], T=30)[0] for x0 in X0te]
    c = np.mean(C, 0)
    return dict(err_geo=geo(eS / e0), cons_mean=c.tolist())


# gradient check of the quantized backward (straight-through) against the exact backward at delta = 0
chk = make(5, 'local', 0.0); chk.loss_kind = 'rel'; L0, g0 = chk.loss_and_grad(Xtr[:8], np.full(5, 0.2))
ref = Unfolded(mas, 5, 'local'); ref.th = {k: v.copy() for k, v in chk.th.items()}; L1, g1 = ref.loss_and_grad(Xtr[:8], np.full(5, 0.2))
print('check vs exact backward:', abs(L0 - L1), max(np.abs(g0[k] - g1[k]).max() for k in g0), flush=True)

O = json.load(open('p1_qat_results.json'))
t0 = time.time()
for S in [5, 10]:
    for delta in [1e-3, 1e-2, 1e-1]:
        key = f'S{S}_d{delta:g}'; row = O[key]
        for lk in ['geo', 'abs']:
            for mode in ['local', 'shared']:
                net, tt = train(S, mode, delta, loss_kind=lk)
                d = evaluate(net); d['train_time'] = tt
                tau, om, ka = net.params(); d['mean_om'] = np.abs(om).mean(1).tolist(); d['mean_ka'] = np.abs(ka).mean(1).tolist()
                row[f'qat{lk}_{mode}'] = d
                np.save(f'params_qat{lk}_{key}_{mode}.npy', {'tau': tau, 'om': om, 'ka': ka}, allow_pickle=True)
        print(key, {k: ('%.3e' % v['err_geo'], '%.2e' % v['cons_mean'][15], '%.2e' % v['cons_mean'][30]) for k, v in row.items() if k.startswith('qatgeo') or k.startswith('qatabs')},
              '%.0fs' % (time.time() - t0), flush=True)
        json.dump(O, open('p1_qat_results.json', 'w'))
print('done')
