"""Learning curves (loss (13) on the full training and test sets) vs. iteration and training time.
Retrains the six networks with the same seeds as run_experiments.py and checks that the parameters
match the stored ones, so the curves belong to the networks reported in the paper."""
import json, time
import numpy as np
src = open('run_experiments.py').read()
exec(src.split('# ---------------- ADMM baseline')[0])
R = json.load(open('results.json'))
best_rho = {int(k): v for k, v in R['admm']['best_rho'].items()}; rho_tail = R['admm']['rho_tail']
exec(src[src.index('# ---------------- train learned optimizers'):src.index('\n\nnets = {}')])
OUT = {}
for S in [5, 10, 20]:
    for mode in ['local', 'shared']:
        key = f'S{S}_{mode}'
        net, hist, tt, curve = train(S, mode, eval_every=25)
        P = np.load(f'params_{key}.npy', allow_pickle=True).item()
        dev = max(np.abs(a - P[k]).max() / (np.abs(P[k]).max()) for k, a in zip(['tau', 'om', 'ka'], net.params()))
        curve['train_time_s'] = tt; curve['param_dev_vs_paper'] = float(dev)
        OUT[key] = curve
        print(key, 'time %.1fs' % tt, 'J train %.3f -> %.3f, test %.3f -> %.3f' % (curve['J_train'][0], curve['J_train'][-1], curve['J_test'][0], curve['J_test'][-1]),
              'rel@S test %.3e' % curve['rel_test'][-1], 'param dev vs paper %.1e' % dev, flush=True)
        json.dump(OUT, open('p1_learning_curves.json', 'w'))
print('done')
