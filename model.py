"""
Problem data for the MPC-based optimal consensus problem and its reduced form.

Reduced form (derived in Section 4 of the paper):
  for fixed v_i, minimizing over (z_i,u_i) in D_i gives
     f_i(v_i) = 1/2 v_i' Gam_i v_i - b_i' v_i + const,
  Gam_i = 2 Q_i + Cb_i' N_i^{-1} Cb_i,       N_i = 1/2 (Ab Qb^-1 Ab' + Bb Rb^-1 Bb')
  b_i   = Om_i x_i(t),  Om_i = 2 Q_i + Cb_i' N_i^{-1} E1 A_i
  ubar_i = 1/2 Rb^-1 Bb' N^-1 (dbar_i - Cb_i v_i)
"""
import numpy as np
import scipy.linalg as sla
import networkx as nx


def double_integrator(alpha):
    I2 = np.eye(2)
    A = np.block([[I2, alpha * I2], [np.zeros((2, 2)), I2]])
    B = np.vstack([alpha ** 2 / 2 * I2, alpha * I2])
    return A, B


def agent_data(A, B, Q, R, K):
    n, m = B.shape
    P = sla.solve_discrete_are(A, B, Q, R)
    S = np.diag(np.ones(K - 1), -1)                     # lower shift
    Ab = np.eye(n * K) - np.kron(S, A)
    Bb = -np.kron(np.eye(K), B)
    Cb = np.vstack([np.eye(n)] + [np.eye(n) - A] * (K - 1))
    Qb = sla.block_diag(np.kron(np.eye(K - 1), Q), P)
    Rb = np.kron(np.eye(K), R)
    E1 = np.vstack([np.eye(n), np.zeros((n * (K - 1), n))])
    Nm = 0.5 * (Ab @ np.linalg.solve(Qb, Ab.T) + Bb @ np.linalg.solve(Rb, Bb.T))
    NiC = np.linalg.solve(Nm, Cb)
    NiE = np.linalg.solve(Nm, E1 @ A)
    Gam = 2 * Q + Cb.T @ NiC
    Gam = 0.5 * (Gam + Gam.T)
    Om = 2 * Q + Cb.T @ NiE
    # ubar = 1/2 Rb^-1 Bb' N^-1 (E1 A x - Cb v) ; applied input = first m rows
    Ku = 0.5 * np.linalg.solve(Rb, Bb.T)
    Kx = (Ku @ NiE)[:m]
    Kv = -(Ku @ NiC)[:m]
    return dict(A=A, B=B, Q=Q, R=R, P=P, Ab=Ab, Bb=Bb, Cb=Cb, Qb=Qb, Rb=Rb, E1=E1,
                Gam=Gam, Om=Om, Kx=Kx, Kv=Kv, n=n, m=m, K=K)


def make_graph(N, seed, radius=None):
    rng = np.random.default_rng(seed)
    if radius is None:
        radius = 1.6 * np.sqrt(np.log(N) / (np.pi * N))
    for trial in range(1000):
        pos = rng.uniform(0, 1, size=(N, 2))
        G = nx.random_geometric_graph(N, radius, pos={i: pos[i] for i in range(N)})
        if nx.is_connected(G):
            return G, pos
    raise RuntimeError("no connected graph")


class MAS:
    """Multi-agent system + graph; supports heterogeneous agents."""

    def __init__(self, agents, G):
        self.agents = agents
        self.N = len(agents)
        self.n = agents[0]['n']
        self.G = G
        edges = np.array(sorted((min(i, j), max(i, j)) for i, j in G.edges()))
        self.edges = edges
        self.E = len(edges)
        D = np.zeros((self.E, self.N))
        D[np.arange(self.E), edges[:, 0]] = 1.0
        D[np.arange(self.E), edges[:, 1]] = -1.0
        self.D = D                          # incidence, L = D' D (unit weights a_ij = 1)
        import scipy.sparse as sp
        self.Ds = sp.csr_matrix(D); self.DsT = self.Ds.T.tocsr()
        self.a = np.ones(self.E)
        self.L = D.T @ D
        self.deg = np.diag(self.L).copy()
        self.Gam = np.stack([ag['Gam'] for ag in agents])            # (N,n,n)
        self.Om = np.stack([ag['Om'] for ag in agents])
        lam, U = np.linalg.eigh(self.Gam)                            # Gam_i = U diag(lam) U'
        self.lam, self.U = lam, U
        self.Gam_inv = np.linalg.inv(self.Gam)
        self.SumGam_inv = np.linalg.inv(self.Gam.sum(0))

    # ---- problem data for a batch of states x: (Bt,N,n)
    def b_of_x(self, x):
        return np.einsum('ikl,bil->bik', self.Om, x)

    def v_star(self, x):
        b = self.b_of_x(x)
        vs = np.einsum('kl,bl->bk', self.SumGam_inv, b.sum(1))
        return np.repeat(vs[:, None, :], self.N, axis=1)

    def v_local(self, x):
        return np.einsum('ikl,bil->bik', self.Gam_inv, self.b_of_x(x))

    def inputs(self, x, v):
        return np.stack([ag['Kx'] @ x[i] + ag['Kv'] @ v[i] for i, ag in enumerate(self.agents)])

    def step(self, x, v):
        u = self.inputs(x, v)
        xn = np.stack([ag['A'] @ x[i] + ag['B'] @ u[i] for i, ag in enumerate(self.agents)])
        return xn, u

    def Dmul(self, v):
        """incidence times v: (Bt,N,n) -> (Bt,E,n)"""
        Bt = v.shape[0]
        out = self.Ds @ v.transpose(1, 0, 2).reshape(self.N, -1)
        return out.reshape(self.E, Bt, -1).transpose(1, 0, 2)

    def DTmul(self, e):
        Bt = e.shape[0]
        out = self.DsT @ e.transpose(1, 0, 2).reshape(self.E, -1)
        return out.reshape(self.N, Bt, -1).transpose(1, 0, 2)

    def lap(self, w, v):
        """(L_w v)_i = sum_j w_ij (v_i - v_j); w per edge (E,), v (Bt,N,n)."""
        return self.DTmul(w[None, :, None] * self.Dmul(v))


def centralized_qp(mas, x):
    """Solve problem (eq_equiv_optProb) directly by its KKT system (one instance x: (N,n))."""
    ags = mas.agents
    n, K, N = mas.n, ags[0]['K'], mas.N
    m = ags[0]['m']
    nz, nu, nv = n * K, m * K, n
    blk = nz + nu + nv
    H = np.zeros((N * blk, N * blk)); f = np.zeros(N * blk)
    Aeq = []; beq = []
    for i, ag in enumerate(ags):
        o = i * blk
        H[o:o + nz, o:o + nz] = 2 * ag['Qb']
        H[o + nz:o + nz + nu, o + nz:o + nz + nu] = 2 * ag['Rb']
        H[o + nz + nu:o + blk, o + nz + nu:o + blk] = 2 * ag['Q']
        f[o + nz + nu:o + blk] = -2 * ag['Q'] @ x[i]
        row = np.zeros((nz, N * blk))
        row[:, o:o + nz] = ag['Ab']; row[:, o + nz:o + nz + nu] = ag['Bb']; row[:, o + nz + nu:o + blk] = ag['Cb']
        Aeq.append(row); beq.append(ag['E1'] @ ag['A'] @ x[i])
    # consensus v_i - v_{i+1} = 0
    for i in range(N - 1):
        row = np.zeros((n, N * blk))
        row[:, i * blk + nz + nu:(i + 1) * blk] = np.eye(n)
        row[:, (i + 1) * blk + nz + nu:(i + 2) * blk] = -np.eye(n)
        Aeq.append(row); beq.append(np.zeros(n))
    Aeq = np.vstack(Aeq); beq = np.concatenate(beq)
    KKT = np.block([[H, Aeq.T], [Aeq, np.zeros((Aeq.shape[0], Aeq.shape[0]))]])
    sol = np.linalg.solve(KKT, np.concatenate([-f, beq]))[:N * blk]
    v = np.stack([sol[i * blk + nz + nu:(i + 1) * blk] for i in range(N)])
    u0 = np.stack([sol[i * blk + nz:i * blk + nz + m] for i in range(N)])
    return v, u0


def admm_paper_step(mas, x, v, y, rho, beta):
    """One proximal-ADMM iteration exactly as eqs (15)-(16) of the paper (mu-form), unquantized."""
    out_v = np.zeros_like(v);
    for i, ag in enumerate(mas.agents):
        n = mas.n
        lapv = sum(v[i] - v[j] for j in mas.G.neighbors(i))
        q = 2 * ag['Q'] @ x[i]
        r = y[i] + q + rho * beta * v[i] - rho * lapv
        Dm = np.linalg.inv(rho * beta * np.eye(n) + 2 * ag['Q'])
        M = 0.5 * ag['Ab'] @ np.linalg.solve(ag['Qb'], ag['Ab'].T) + 0.5 * ag['Bb'] @ np.linalg.solve(ag['Rb'], ag['Bb'].T) \
            + ag['Cb'] @ Dm @ ag['Cb'].T
        dbar = ag['E1'] @ ag['A'] @ x[i]
        mu = np.linalg.solve(M, dbar - ag['Cb'] @ Dm @ r)
        out_v[i] = Dm @ (ag['Cb'].T @ mu + r)
    y_new = y - rho * np.stack([sum(out_v[i] - out_v[j] for j in mas.G.neighbors(i)) for i in range(mas.N)])
    return out_v, y_new
