import json, time
import numpy as np
from model import *
from unfolded import Unfolded, Adam

OUT = {}
rng = np.random.default_rng(2025)
N, K, n = 120, 10, 4
G, pos = make_graph(N, 7)
agents = [agent_data(*double_integrator(0.5), np.eye(4), np.eye(2), K) for _ in range(N)]
mas = MAS(agents, G)
lamL = np.sort(np.linalg.eigvalsh(mas.L))
OUT['graph'] = dict(N=N, E=int(mas.E), max_deg=int(mas.deg.max()), min_deg=int(mas.deg.min()),
                    mean_deg=float(mas.deg.mean()), lambda2=float(lamL[1]), lambdaN=float(lamL[-1]))
np.save('graph_pos.npy', pos); np.save('graph_edges.npy', mas.edges)
print(OUT['graph'])
beta = 2 * mas.deg.max()


def sample_x0(M, rng):
    p = rng.uniform(-10, 10, (M, N, 2)); th = rng.uniform(-10, 10, (M, N, 2))
    w = rng.uniform(-1, 1, (M, N, 2))
    return np.concatenate([p - th, w], axis=2)


def exact_traj(x0, T=15):
    xs = [x0]; x = x0
    for t in range(T):
        v = mas.v_star(x[None])[0]
        x, _ = mas.step(x, v); xs.append(x)
    return np.stack(xs)


def dataset(M, rng):
    X0 = sample_x0(M, rng)
    return np.concatenate([exact_traj(x0) for x0 in X0])      # (M*16, N, n)


t0 = time.time()
Xtr = dataset(200, rng); Xte = dataset(50, np.random.default_rng(99))
print('data', Xtr.shape, Xte.shape, time.time() - t0)


def rel_err_curve(net, X, n_extra=0, tail=None):
    traj, _ = net.forward(X, tail=(n_extra, *tail) if n_extra else None)
    vs = mas.v_star(X)
    e0 = np.sqrt(((traj[0] - vs) ** 2).sum((1, 2)))
    E = np.stack([np.sqrt(((v - vs) ** 2).sum((1, 2))) / e0 for v in traj])   # (S+1, M)
    return E


def summary(E):
    return dict(mean=E.mean(1).tolist(), geomean=np.exp(np.log(E + 1e-300).mean(1)).tolist(),
                p90=np.quantile(E, 0.9, axis=1).tolist())


# ---------------- ADMM baseline: tune rho for each budget S
rhos = np.logspace(-3, 1, 41)
Smax = 200
curves = []
for rho in rhos:
    net = Unfolded(mas, Smax, 'const'); net.init_from_admm(rho, beta)
    E = rel_err_curve(net, Xtr[::16])
    curves.append(np.exp(np.log(E).mean(1)))
curves = np.array(curves)                                     # (n_rho, Smax+1)
best_rho = {S: float(rhos[np.argmin(curves[:, S])]) for S in [5, 10, 20, 50, 100, 200]}
rho_tail = best_rho[200]
OUT['admm'] = dict(beta=beta, best_rho=best_rho, rho_tail=rho_tail)
print('best rho', best_rho)

# ---------------- train learned optimizers
def eval_loss(net, X, w, chunk=400):
    """Loss (13) on a whole set X (no gradient), and geometric-mean relative error at s = S."""
    S = net.S; num = np.zeros(S); rel = []
    for k in range(0, len(X), chunk):
        x = X[k:k + chunk]; traj, _ = net.forward(x); vs = mas.v_star(x)
        e0 = ((traj[0] - vs) ** 2).sum((1, 2))
        for s in range(1, S + 1):
            num[s - 1] += (((traj[s] - vs) ** 2).sum((1, 2)) / e0).sum()
        rel.append(np.sqrt(((traj[S] - vs) ** 2).sum((1, 2)) / e0))
    J = float((w * np.log(num / len(X))).sum())
    return J, float(np.exp(np.log(np.concatenate(rel)).mean()))


def train(S, mode, iters=1500, bs=64, lr=0.03, seed=0, eval_every=None):
    """Adam on loss (13). If eval_every is set, the loss on the full training and test sets is
    recorded every eval_every iterations, with the training time spent so far (evaluation excluded).
    Evaluation does not use the random generator, so the trained network is the same either way."""
    r = np.random.default_rng(seed)
    net = Unfolded(mas, S, mode); net.init_from_admm(best_rho.get(S, rho_tail), beta)
    opt = Adam(net.th, lr=lr)
    w = np.full(S, 0.5 / S); w[-1] += 1.0                    # deep supervision + final layer
    hist = []; curve = dict(it=[], time=[], J_train=[], J_test=[], rel_train=[], rel_test=[])
    t_train = 0.0

    def record(it):
        Jtr, rtr = eval_loss(net, Xtr, w); Jte, rte = eval_loss(net, Xte, w)
        for k, v in zip(curve, (it, t_train, Jtr, Jte, rtr, rte)): curve[k].append(v)

    if eval_every: record(0)
    for it in range(iters):
        t1 = time.time()
        idx = r.integers(0, len(Xtr), bs)
        L, g = net.loss_and_grad(Xtr[idx], w)
        lr_it = lr * 0.5 * (1 + np.cos(np.pi * it / iters)) + 1e-4
        opt.step(g, lr_it)
        t_train += time.time() - t1
        hist.append(L)
        if eval_every and ((it + 1) % eval_every == 0 or it + 1 == iters): record(it + 1)
    return net, hist, t_train, (curve if eval_every else None)

nets = {}
for S in [5, 10, 20]:
    for mode in ['local', 'shared']:
        net, hist, tt, curve = train(S, mode, eval_every=25)
        nets[(S, mode)] = net
        Ete = rel_err_curve(net, Xte, n_extra=300, tail=(rho_tail, beta))
        adm = Unfolded(mas, S, 'const'); adm.init_from_admm(best_rho[S], beta)
        Ead = rel_err_curve(adm, Xte, n_extra=300, tail=(rho_tail, beta))
        key = f'S{S}_{mode}'
        OUT[key] = dict(train_time_s=tt, n_params=int(net.n_params()), loss_hist=hist[::10], learning_curve=curve,
                        l2o=summary(Ete), admm=summary(Ead))
        print(key, 'params', net.n_params(), 'time %.1f' % tt,
              'L2O geo@S %.3e  ADMM geo@S %.3e' % (OUT[key]['l2o']['geomean'][S], OUT[key]['admm']['geomean'][S]))
        np.save(f'params_{key}.npy', {k: v for k, v in zip(['tau', 'om', 'ka'], net.params())}, allow_pickle=True)

# plain ADMM (tail rho) from scratch, long run, for rounds-to-tolerance
adm = Unfolded(mas, 1, 'const'); adm.init_from_admm(rho_tail, beta)
Eplain = rel_err_curve(adm, Xte, n_extra=600, tail=(rho_tail, beta))
OUT['admm_plain'] = summary(Eplain)


def rounds_to(E_geo, tol):
    idx = np.where(np.array(E_geo) <= tol)[0]
    return int(idx[0]) if len(idx) else None


OUT['rounds_to_tol'] = {}
for tol in [1e-2, 1e-3, 1e-4]:
    d = {'admm_plain': rounds_to(OUT['admm_plain']['p90'], tol)}
    for S in [5, 10, 20]:
        for mode in ['local', 'shared']:
            d[f'S{S}_{mode}'] = rounds_to(OUT[f'S{S}_{mode}']['l2o']['p90'], tol)
    OUT['rounds_to_tol'][str(tol)] = d
print(OUT['rounds_to_tol'])

# ---------------- closed-loop certificate: x(t+1) = A_cl x(t)
def T_map(net, S):
    I = np.eye(N * n).reshape(N * n, N, n)
    traj, _ = net.forward(I, S=S)
    return traj[-1].reshape(N * n, N * n).T                  # v = T x (column j = response to e_j)


def closed_loop_matrix(T):
    Ad = sla.block_diag(*[ag['A'] + ag['B'] @ ag['Kx'] for ag in agents])
    Bv = sla.block_diag(*[ag['B'] @ ag['Kv'] for ag in agents])
    return Ad + Bv @ T


def certificate(Acl):
    ev = np.linalg.eigvals(Acl)
    order = np.argsort(np.abs(ev - 1))
    ones = ev[order[:2]]
    rest = ev[order[2:]]
    rank_def = N * n - np.linalg.matrix_rank(Acl - np.eye(N * n), tol=1e-8)
    return dict(eig_at_one=[float(abs(z - 1)) for z in ones], geo_mult_one=int(rank_def),
                rho_dis=float(np.abs(rest).max()))


Tex = np.einsum('kl,ijlm->ikjm', mas.SumGam_inv, np.repeat(mas.Om[None], N, 0)).reshape(N * n, N * n)
OUT['cert'] = {'exact': certificate(closed_loop_matrix(Tex))}
for S in [5, 10, 20]:
    adm = Unfolded(mas, S, 'const'); adm.init_from_admm(best_rho[S], beta)
    OUT['cert'][f'admm_S{S}'] = certificate(closed_loop_matrix(T_map(adm, S)))
    for mode in ['local', 'shared']:
        OUT['cert'][f'l2o_S{S}_{mode}'] = certificate(closed_loop_matrix(T_map(nets[(S, mode)], S)))
print(json.dumps(OUT['cert'], indent=1))

# ---------------- closed-loop simulation (15 steps), 50 test initial conditions
def closed_loop(x0, solver, T=15):
    x = x0; cons = []; unorm = []; cost = 0.0
    for t in range(T + 1):
        Dx = np.abs(x[mas.edges[:, 0]] - x[mas.edges[:, 1]]).max()
        cons.append(float(Dx))
        if t == T: break
        v = solver(x)
        xn, u = mas.step(x, v)
        unorm.append(float(np.linalg.norm(u, axis=1).sum()))
        # stage cost w.r.t. the network consensus point (final average of exact solution)
        x = xn
    return cons, unorm


def solver_exact(x): return mas.v_star(x[None])[0]
def make_solver(net, S): return lambda x: net.forward(x[None], S=S)[0][-1][0]

X0te = sample_x0(50, np.random.default_rng(123))
CL = {}
solvers = {'exact': solver_exact}
for S in [5, 10, 20]:
    adm = Unfolded(mas, S, 'const'); adm.init_from_admm(best_rho[S], beta)
    solvers[f'admm_S{S}'] = make_solver(adm, S)
    for mode in ['local', 'shared']:
        solvers[f'l2o_S{S}_{mode}'] = make_solver(nets[(S, mode)], S)
for name, sol in solvers.items():
    C = []; Uu = []
    for x0 in X0te:
        c, u = closed_loop(x0, sol); C.append(c); Uu.append(u)
    CL[name] = dict(cons_mean=np.mean(C, 0).tolist(), cons_max=np.max(C, 0).tolist(),
                    u_mean=np.mean(Uu, 0).tolist(),
                    cons_example=C[0], u_example=Uu[0])
OUT['closed_loop'] = CL
for k, v in CL.items():
    print(k, 'cons t=5,10,15: %.2e %.2e %.2e' % (v['cons_mean'][5], v['cons_mean'][10], v['cons_mean'][15]))

# ---------------- online compute time per layer (per agent, worst case)
x = X0te[0]
tau, om, ka = nets[(10, 'local')].params()
ag_t = []
nbrs = [list(G.neighbors(i)) for i in range(N)]
Minv = [[np.linalg.inv(mas.Gam[i] + tau[s, i] * np.eye(n)) for i in range(N)] for s in range(10)]
v = mas.v_local(x[None])[0]; y = np.zeros_like(v); b = mas.b_of_x(x[None])[0]
eidx = {tuple(e): k for k, e in enumerate(mas.edges)}
for i in range(N):
    t0 = time.perf_counter()
    for rep in range(200):
        acc = np.zeros(n)
        for j in nbrs[i]:
            acc += om[3, eidx[(min(i, j), max(i, j))]] * (v[i] - v[j])
        r = y[i] + b[i] + tau[3, i] * v[i] - acc
        vn = Minv[3][i] @ r
    ag_t.append((time.perf_counter() - t0) / 200)
OUT['layer_time_us_max'] = 1e6 * max(ag_t)
OUT['layer_time_us_mean'] = 1e6 * float(np.mean(ag_t))

# ---------------- generalization of shared-parameter network to unseen graphs
gen = []
for (Ng, seed) in [(60, 11), (120, 12), (120, 13), (240, 14)]:
    Gg, _ = make_graph(Ng, seed)
    masg = MAS([agent_data(*double_integrator(0.5), np.eye(4), np.eye(2), K) for _ in range(Ng)], Gg)
    betag = 2 * masg.deg.max()
    rg = np.random.default_rng(seed)
    p = rg.uniform(-10, 10, (200, Ng, 2)); th = rg.uniform(-10, 10, (200, Ng, 2)); w = rg.uniform(-1, 1, (200, Ng, 2))
    Xg = np.concatenate([p - th, w], 2)
    row = dict(N=Ng, E=int(masg.E), max_deg=int(masg.deg.max()))
    for S in [10]:
        src = nets[(S, 'shared')]
        net = Unfolded(masg, S, 'shared'); net.th = {k: v.copy() for k, v in src.th.items()}
        adm = Unfolded(masg, S, 'const'); adm.init_from_admm(best_rho[S], betag)
        # re-tuned ADMM on this graph (oracle tuning)
        best = np.inf
        for rho in rhos:
            a2 = Unfolded(masg, S, 'const'); a2.init_from_admm(rho, betag)
            tr, _ = a2.forward(Xg[:50]); vs = masg.v_star(Xg[:50]); e0 = np.sqrt(((tr[0]-vs)**2).sum((1,2)))
            gm = np.exp(np.mean(np.log(np.sqrt(((tr[-1]-vs)**2).sum((1,2)))/e0)))
            best = min(best, gm)
        def geo(nt):
            tr, _ = nt.forward(Xg); vs = masg.v_star(Xg); e0 = np.sqrt(((tr[0]-vs)**2).sum((1,2)))
            return float(np.exp(np.mean(np.log(np.sqrt(((tr[-1]-vs)**2).sum((1,2)))/e0))))
        row.update({f'l2o_shared_S{S}': geo(net), f'admm_S{S}': geo(adm), f'admm_retuned_S{S}': float(best)})
    gen.append(row); print(row)
OUT['generalization'] = gen

json.dump(OUT, open('results.json', 'w'))
print('done', time.time() - t0)
