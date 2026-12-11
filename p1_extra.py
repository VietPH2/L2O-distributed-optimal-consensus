"""Add-ons: (1) ADMM with fixed rho = 1 as an untuned baseline; (2) quantized messages (validation only)."""
import json, time
import numpy as np
exec(open('run_experiments.py').read().split('# ---------------- ADMM baseline')[0])
src = open('run_experiments.py').read()
exec(src[src.index('# ---------------- closed-loop certificate'):src.index('Tex = np.einsum')])   # T_map, closed_loop_matrix, certificate
exec(src[src.index('def closed_loop('):src.index('X0te = sample_x0')])                            # closed_loop, solvers
R = json.load(open('results.json')); best_rho = {int(k): v for k, v in R['admm']['best_rho'].items()}; rho_tail = R['admm']['rho_tail']
X0te = sample_x0(50, np.random.default_rng(123))
O = {}


def loaded(S, mode):
    P = np.load(f'params_S{S}_{mode}.npy', allow_pickle=True).item()
    net = Unfolded(mas, S, 'local'); net.params = lambda P=P: (P['tau'], P['om'], P['ka']); return net


def admm(S, rho):
    a = Unfolded(mas, S, 'const'); a.init_from_admm(rho, beta); return a


geo = lambda E: float(np.exp(np.log(E + 1e-300).mean()))
# ---------- (1) fixed rho = 1
t0 = time.time()
O['rho1'] = {}
for S in [5, 10, 20]:
    a = admm(S, 1.0)
    E = rel_err_curve(a, Xte)
    O['rho1'][f'S{S}'] = dict(err_geo=geo(E[S]), curve_geo=np.exp(np.log(E).mean(1)).tolist(),
                              cert=certificate(closed_loop_matrix(T_map(a, S))))
    C = [closed_loop(x0, make_solver(a, S))[0] for x0 in X0te]
    O['rho1'][f'S{S}']['cons_mean'] = np.mean(C, 0).tolist()
    print('rho=1 S', S, 'err %.3e' % O['rho1'][f'S{S}']['err_geo'], 'rho_dis %.4f' % O['rho1'][f'S{S}']['cert']['rho_dis'],
          'cons15 %.3e' % O['rho1'][f'S{S}']['cons_mean'][15], '%.0fs' % (time.time() - t0), flush=True)
a = admm(1, 1.0)
Ep = rel_err_curve(a, Xte, n_extra=600, tail=(1.0, beta))
p90 = np.quantile(Ep, 0.9, axis=1)
O['rho1']['rounds_to_tol'] = {str(t): (int(np.where(p90 <= t)[0][0]) if (p90 <= t).any() else None) for t in [1e-2, 1e-3, 1e-4, 1e-6]}
O['rho1']['p90'] = p90.tolist()
print('rho=1 rounds', O['rho1']['rounds_to_tol'], flush=True)


# ---------- (2) quantized messages: uniform quantizer of step delta on every transmitted v
def qforward(tau, om, ka, x, S, delta):
    Q = (lambda v: v) if delta == 0 else (lambda v: delta * np.round(v / delta))
    b = mas.b_of_x(x); v = mas.v_local(x); y = np.zeros_like(v); traj = [v]
    for s in range(S):
        r = y + b + tau[s][None, :, None] * v - mas.lap(om[s], Q(v))
        v = (mas.U @ (((r[..., None, :] @ mas.U)[..., 0, :]) / (mas.lam[None] + tau[s][None, :, None]))[..., None])[..., 0]
        y = y - mas.lap(ka[s], Q(v)); traj.append(v)
    return traj


def methods(S):
    M = {'admm_tuned': admm(S, best_rho[S]).params(), 'admm_rho1': admm(S, 1.0).params(),
         'l2o_local': loaded(S, 'local').params(), 'l2o_shared': loaded(S, 'shared').params()}
    return M


O['quant'] = {}
vs = mas.v_star(Xte)
for S in [5, 10]:
    for name, (tau, om, ka) in methods(S).items():
        row = {}
        for delta in [0, 1e-3, 1e-2, 1e-1]:
            tr = qforward(tau, om, ka, Xte, S, delta)
            e0 = np.sqrt(((tr[0] - vs) ** 2).sum((1, 2))); eS = np.sqrt(((tr[-1] - vs) ** 2).sum((1, 2)))
            d = dict(err_geo=geo(eS / e0))
            sol = lambda x, tau=tau, om=om, ka=ka, delta=delta: qforward(tau, om, ka, x[None], S, delta)[-1][0]
            C = [closed_loop(x0, sol, T=30)[0] for x0 in X0te]
            d['cons_mean'] = np.mean(C, 0).tolist()
            row[str(delta)] = d
        O['quant'][f'S{S}_{name}'] = row
        print('quant S', S, name, {k: ('%.2e' % v['err_geo'], '%.2e' % v['cons_mean'][15], '%.2e' % v['cons_mean'][30]) for k, v in row.items()},
              '%.0fs' % (time.time() - t0), flush=True)
json.dump(O, open('p1_extra_results.json', 'w')); print('done')
