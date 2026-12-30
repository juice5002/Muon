import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
out=Path('results')
a=np.loadtxt(out/'adamw_history.csv',delimiter=',',skiprows=1)
m=np.loadtxt(out/'muon_history.csv',delimiter=',',skiprows=1)
fig,ax=plt.subplots(1,2,figsize=(10,4.2))
ax[0].plot(a[:,0],a[:,1],label='AdamW',lw=2)
ax[0].plot(m[:,0],m[:,1],label='Muon',lw=2)
ax[0].set_xlabel('step'); ax[0].set_ylabel('evaluation loss'); ax[0].set_yscale('log'); ax[0].grid(alpha=.3); ax[0].legend()
ax[1].plot(a[:,0],a[:,2],label='AdamW',lw=2)
ax[1].plot(m[:,0],m[:,2],label='Muon',lw=2)
ax[1].set_xlabel('step'); ax[1].set_ylabel('gradient Frobenius norm'); ax[1].set_yscale('log'); ax[1].grid(alpha=.3)
fig.suptitle('AdamW vs Muon on noisy matrix regression')
fig.tight_layout()
fig.savefig(out/'adamw_vs_muon.png',dpi=180)
