"""Add-on: cyclic repetition of the learned S-layer network vs. ADMM continuation.
Repetition: after S layers, restart the same S layers from (v(S), y(S)); 'periodic' learned optimizer."""
import json, time
import numpy as np
import scipy.linalg as sla
from model import *
from unfolded import Unfolded

R = json.load(open('results.json')); rho_tail, beta = R['admm']['rho_tail'], R['admm']['beta']
N, K, n = 120, 10, 4
G, pos = make_graph(N, 7)
agents = [agent_data(*double_integrator(0.5), np.eye(4), np.eye(2), K) for _ in range(N)]
mas = MAS(agents, G)


def sample_x0(M, rng):
    p = rng.uniform(-10, 10, (M, N, 2)); th = rng.uniform(-10, 10, (M, N, 2)); w = rng.uniform(-1, 1, (M, N, 2))
    return np.concatenate([p - th, w], axis=2)


def exact_traj(x0, T=15):
    xs = [x0]; x = x0
    for t in range(T):
        x, _ = mas.step(x, mas.v_star(x[None])[0]); xs.append(x)
    return np.stack(xs)


Xte = np.concatenate([exact_traj(x0) for x0 in sample_x0(50, np.random.default_rng(99))])
vs = mas.v_star(Xte)
TOT = 320   # total rounds, same horizon as the stored ADMM-continuation curves (S + 300)


def net_from(S, mode):
    P = np.load(f'params_S{S}_{mode}.npy', allow_pickle=True).item()
    net = Unfolded(mas, S, 'local'); net.params = lambda P=P: (P['tau'], P['om'], P['ka'])
    return net


def cyclic_curve(net, S):
    v, y = None, None; traj = None
    while traj is None or len(traj) < TOT + 1:
        tr, y = net.forward(Xte, v0=v, y0=y)
        traj = tr if traj is None else traj + tr[1:]
        v = tr[-1]
    traj = traj[:TOT + 1]
    e0 = np.sqrt(((traj[0] - vs) ** 2).sum((1, 2)))
    return np.stack([np.sqrt(((v - vs) ** 2).sum((1, 2))) / e0 for v in traj])


def summary(E):
    return dict(geomean=np.exp(np.log(E + 1e-300).mean(1)).tolist(), p90=np.quantile(E, 0.9, axis=1).tolist())


def rounds_to(c, tol):
    i = np.where(np.array(c) <= tol)[0]; return int(i[0]) if len(i) else None


# ---- exact rate: error map of one cycle on {sum_i e_y,i = 0}
Nn = N * n
S1 = np.kron(np.ones((N, 1)), np.eye(n)) / np.sqrt(N)
Yp = np.linalg.qr(np.hstack([S1, np.random.default_rng(0).normal(size=(Nn, Nn - n))]))[0][:, n:]
Vb = sla.block_diag(np.eye(Nn), Yp)               # basis of the invariant subspace


def cycle_matrix(layers):
    """layers: list of (tau, om, ka); error recursion with b = 0 (homogeneous)."""
    I = np.eye(2 * Nn); v = I[:, :Nn].reshape(-1, N, n); y = I[:, Nn:].reshape(-1, N, n)
    for tau, om, ka in layers:
        r = y + tau[None, :, None] * v - mas.lap(om, v)
        v = (mas.U @ ((r[..., None, :] @ mas.U)[..., 0, :] / (mas.lam[None] + tau[None, :, None]))[..., None])[..., 0]
        y = y - mas.lap(ka, v)
    Phi = np.concatenate([v.reshape(2 * Nn, -1), y.reshape(2 * Nn, -1)], 1).T
    return np.abs(np.linalg.eigvals(np.linalg.pinv(Vb) @ Phi @ Vb)).max()


OUT = {}
admm_layer = (np.full(N, rho_tail * beta), np.full(mas.E, rho_tail) * mas.a, np.full(mas.E, rho_tail) * mas.a)
r_admm = cycle_matrix([admm_layer]); OUT['admm_rate_per_round'] = float(r_admm)
print('ADMM(rho_tail) per-round rate', r_admm, flush=True)
for S in [5, 10, 20]:
    for mode in ['local', 'shared']:
        t0 = time.time(); key = f'S{S}_{mode}'
        net = net_from(S, mode); tau, om, ka = net.params()
        rc = cycle_matrix([(tau[s], om[s], ka[s]) for s in range(S)])
        E = cyclic_curve(net, S)
        OUT[key] = dict(rate_cycle=float(rc), rate_per_round=float(rc ** (1 / S)), cyclic=summary(E))
        print(key, 'cycle radius %.4g, per round %.4f' % (rc, rc ** (1 / S)),
              'p90 at S,2S,4S: %.2e %.2e %.2e' % tuple(OUT[key]['cyclic']['p90'][k * S] for k in (1, 2, 4)), '%.0fs' % (time.time() - t0), flush=True)
OUT['rounds_to_tol'] = {}
for tol in [1e-2, 1e-3, 1e-4, 1e-6]:
    d = {'admm_plain': rounds_to(R['admm_plain']['p90'], tol)}
    for S in [5, 10, 20]:
        for mode in ['local', 'shared']:
            k = f'S{S}_{mode}'
            d[k + '_admm'] = rounds_to(R[k]['l2o']['p90'], tol); d[k + '_cyclic'] = rounds_to(OUT[k]['cyclic']['p90'], tol)
    OUT['rounds_to_tol'][str(tol)] = d
print(json.dumps(OUT['rounds_to_tol'], indent=0))
json.dump(OUT, open('p1_repeat_results.json', 'w'))
