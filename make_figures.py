import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = json.load(open('results.json'))
C = dict(admm='#2a78d6', local='#eb6834', shared='#1baf7a', tail='#eda100', exact='#52514d')
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.linewidth': 0.6,
                     'axes.grid': True, 'grid.color': '#e4e3df', 'grid.linewidth': 0.5,
                     'legend.frameon': False, 'lines.linewidth': 1.6})


def fig_conv():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax = axes[0]
    for S, ls in [(5, ':'), (10, '--'), (20, '-')]:
        d = R[f'S{S}_local']
        ax.semilogy(range(S + 1), d['admm']['geomean'][:S + 1], ls, color=C['admm'])
        ax.semilogy(range(S + 1), d['l2o']['geomean'][:S + 1], ls, color=C['local'], marker='o', ms=3)
        ax.semilogy(range(S + 1), R[f'S{S}_shared']['l2o']['geomean'][:S + 1], ls, color=C['shared'], marker='s', ms=3)
    ax.plot([], [], color=C['admm'], label='Tuned ADMM')
    ax.plot([], [], color=C['local'], marker='o', ms=3, label='L2O (agent-wise)')
    ax.plot([], [], color=C['shared'], marker='s', ms=3, label='L2O (shared)')
    for S, ls in [(5, ':'), (10, '--'), (20, '-')]:
        ax.plot([], [], ls, color='#898781', label=f'$S={S}$')
    ax.set_xlabel('communication rounds $s$'); ax.set_ylabel(r'$\|\bar{\mathbf{v}}(s)-\bar{\mathbf{v}}^{opt}\|/\|\bar{\mathbf{v}}(0)-\bar{\mathbf{v}}^{opt}\|$')
    ax.set_title('(a) within the communication budget', fontsize=9)
    ax.legend(fontsize=7, ncol=2, loc='lower left')
    ax = axes[1]
    T = 300
    ax.semilogy(range(T + 1), R['admm_plain']['p90'][:T + 1], color=C['admm'], label='ADMM')
    RC = json.load(open('p1_repeat_results.json'))
    for S, ls in [(5, ':'), (10, '-'), (20, '--')]:
        ax.semilogy(range(T + 1), R[f'S{S}_local']['l2o']['p90'][:T + 1], ls, color=C['local'],
                    label=f'$S={S}$ + ADMM')
        ax.semilogy(range(T + 1), RC[f'S{S}_local']['cyclic']['p90'][:T + 1], ls, color=C['tail'],
                    label=f'$S={S}$ repeated')
    ax.set_xlabel('communication rounds $s$'); ax.set_title('(b) beyond the budget, agent-wise (90th pct.)', fontsize=9)
    ax.set_ylim(1e-8, 2); ax.legend(fontsize=7, loc='upper right')
    fig.tight_layout(); fig.savefig('fig_l2o_convergence.png', dpi=300); fig.savefig('fig_l2o_convergence.pdf')


def fig_cl():
    CL = R['closed_loop']
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    t = np.arange(16)
    S = 5
    series = [('exact', 'Exact MPC (centralized)', C['exact'], '-', None),
              (f'admm_S{S}', f'Tuned ADMM, $S={S}$', C['admm'], '--', 'v'),
              (f'l2o_S{S}_shared', f'L2O shared, $S={S}$', C['shared'], '-', 's'),
              (f'l2o_S{S}_local', f'L2O agent-wise, $S={S}$', C['local'], '-', 'o')]
    for k, lab, c, ls, mk in series:
        axes[0].semilogy(t, CL[k]['cons_mean'], ls, color=c, marker=mk, ms=3, label=lab)
        axes[1].plot(t[:-1], CL[k]['u_mean'], ls, color=c, marker=mk, ms=3, label=lab)
    axes[0].set_xlabel('control step $t$'); axes[0].set_ylabel(r'$\max_{(i,j)\in\mathcal{E}}\|\mathbf{x}_i(t)-\mathbf{x}_j(t)\|_\infty$')
    axes[1].set_xlabel('control step $t$'); axes[1].set_ylabel(r'$\sum_i\|\mathbf{u}_i(t)\|$')
    axes[0].legend(fontsize=7)
    from matplotlib.ticker import MaxNLocator
    for a in axes: a.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_title('(a) consensus error', fontsize=9); axes[1].set_title('(b) total control effort', fontsize=9)
    fig.tight_layout(); fig.savefig('fig_l2o_closedloop.png', dpi=300); fig.savefig('fig_l2o_closedloop.pdf')


def fig_learning(metric='rel'):
    """Learning curves on the full training set (solid) and test set (dashed), vs. iteration and training time.
    metric='rel': geometric-mean relative error at s = S (log scale); metric='J': loss (13)."""
    import os
    if not os.path.exists('p1_learning_curves.json'):
        return
    LC = json.load(open('p1_learning_curves.json'))
    CS = {5: '#2a78d6', 10: '#eb6834', 20: '#1baf7a'}
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.6), sharey='row')
    for r, (mode, name) in enumerate([('local', 'agent-wise'), ('shared', 'shared')]):
        for c, (xk, xl) in enumerate([('it', 'training iteration'), ('time', 'training time [s]')]):
            ax = axes[r, c]
            for S in (5, 10, 20):
                d = LC.get(f'S{S}_{mode}')
                if d is None: continue
                ax.plot(d[xk], d[f'{metric}_train'], '-', color=CS[S], lw=1.4, label=f'$S={S}$, training')
                ax.plot(d[xk], d[f'{metric}_test'], '--', color=CS[S], lw=1.4, label=f'$S={S}$, test')
            ax.set_xlabel(xl); ax.grid(True, color='#e4e3df', lw=0.5)
            if metric == 'rel': ax.set_yscale('log')
            if c == 0: ax.set_ylabel('relative error at $s=S$' if metric == 'rel' else 'loss (14)')
            ax.set_title(f'({"abcd"[2 * r + c]}) {name}, vs. {"iteration" if c == 0 else "time"}', fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=6.5, frameon=False, handlelength=2.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); tag = '' if metric == 'rel' else '_loss'
    fig.savefig(f'fig_l2o_learning{tag}.png', dpi=300); fig.savefig(f'fig_l2o_learning{tag}.pdf')


fig_conv(); fig_cl(); fig_learning('rel'); fig_learning('J')
print('ok')
