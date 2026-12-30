import numpy as np
from pathlib import Path

SEED = 7
rng = np.random.default_rng(SEED)
N = 32
T = 800
noise_std = 0.03
beta1 = 0.9
beta2 = 0.99
wd = 1e-3

# Ill-conditioned matrix regression: f(W)=1/2 ||A W - Y||_F^2 / N^2
A = rng.normal(size=(N, N))
U, _, Vt = np.linalg.svd(A, full_matrices=False)
svals = np.linspace(0.3, 2.0, N)
A = U @ np.diag(svals) @ Vt
W_star = rng.normal(size=(N, N)) / np.sqrt(N)
Y = A @ W_star
W0 = rng.normal(size=(N, N)) / np.sqrt(N)


def loss_grad(W, noisy=True):
    R = A @ W - Y
    loss = 0.5 * np.sum(R * R) / (N * N)
    G = (A.T @ R) / (N * N)
    if noisy:
        G = G + noise_std * rng.normal(size=G.shape) / np.sqrt(N * N)
    return loss, G


def adamw(W):
    m = np.zeros_like(W); v = np.zeros_like(W)
    hist = []
    for t in range(1, T+1):
        lr = 0.05 * (1 - t/(T+1))**0.5 + 0.002
        l, g = loss_grad(W)
        m = beta1*m + (1-beta1)*g
        v = beta2*v + (1-beta2)*(g*g)
        mh = m/(1-beta1**t); vh = v/(1-beta2**t)
        W = (1-lr*wd)*W - lr*mh/(np.sqrt(vh)+1e-8)
        if t % 10 == 0 or t == 1:
            l_eval, ge = loss_grad(W, noisy=False)
            hist.append((t,l_eval,float(np.linalg.norm(ge))))
    return W,hist


def muon(W):
    M = np.zeros_like(W)
    hist = []
    for t in range(1, T+1):
        lr = 0.08 * (1 - t/(T+1))**0.5 + 0.003
        l, g = loss_grad(W)
        M = beta1*M + (1-beta1)*g
        U, _, Vt = np.linalg.svd(M, full_matrices=False)
        O = U @ Vt
        # Matrix-shape gain commonly used in Muon implementations.
        O *= np.sqrt(max(1, N/N))
        W = (1-lr*wd)*W - lr*O
        if t % 10 == 0 or t == 1:
            l_eval, ge = loss_grad(W, noisy=False)
            hist.append((t,l_eval,float(np.linalg.norm(ge))))
    return W,hist

Wa, ha = adamw(W0.copy())
Wm, hm = muon(W0.copy())

out = Path('results'); out.mkdir(exist_ok=True)
np.savetxt(out/'adamw_history.csv', np.array(ha), delimiter=',', header='step,loss,grad_fro', comments='')
np.savetxt(out/'muon_history.csv', np.array(hm), delimiter=',', header='step,loss,grad_fro', comments='')
summary = [
    'optimizer,final_loss,final_grad_fro,final_param_error',
    f'adamw,{ha[-1][1]:.8e},{ha[-1][2]:.8e},{np.linalg.norm(Wa-W_star):.8e}',
    f'muon,{hm[-1][1]:.8e},{hm[-1][2]:.8e},{np.linalg.norm(Wm-W_star):.8e}',
]
(out/'summary.csv').write_text('\n'.join(summary), encoding='utf-8')
print('\n'.join(summary))
