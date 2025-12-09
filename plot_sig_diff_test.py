import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel, wilcoxon
from joblib import Parallel, delayed

# Reload datasets
ds_base = xr.open_dataset("base_monmean_z.nc")
ds_exp = xr.open_dataset("snow_monmean_z.nc")

# Select variable and align
base_data = ds_base["N_AIS"].squeeze()
exp_data = ds_exp["N_AIS"].squeeze()
base_data, exp_data = xr.align(base_data, exp_data)

lev = base_data.lev.values
lat = base_data.lat.values

# t-test
t_stat, p_ttest = ttest_rel(base_data, exp_data, axis=0, nan_policy='omit')
p_ttest_da = xr.DataArray(p_ttest, coords=[("lev", lev), ("lat", lat)])

# Wilcoxon
p_wilcox = np.full_like(p_ttest, np.nan)
for i in range(base_data.shape[1]):
    for j in range(base_data.shape[2]):
        try:
            stat, p = wilcoxon(base_data[:, i, j], exp_data[:, i, j])
            p_wilcox[i, j] = p
        except:
            pass
p_wilcox_da = xr.DataArray(p_wilcox, coords=[("lev", lev), ("lat", lat)])

# Bootstrap
def moving_block_bootstrap_diff(x, y, block_size=3, n_bootstrap=200, seed=42):
    np.random.seed(seed)
    n = len(x)
    block_starts = np.arange(n - block_size + 1)
    diffs = []
    for _ in range(n_bootstrap):
        indices = np.random.choice(block_starts, size=n // block_size, replace=True)
        x_blocks = np.concatenate([x[i:i+block_size] for i in indices])
        y_blocks = np.concatenate([y[i:i+block_size] for i in indices])
        if len(x_blocks) == len(y_blocks):
            diffs.append(np.mean(x_blocks - y_blocks))
    obs_diff = np.mean(x - y)
    diffs = np.array(diffs)
    return np.mean(np.abs(diffs) >= np.abs(obs_diff))

def bootstrap_p(i, j, base, exp):
    x = base[:, i, j]
    y = exp[:, i, j]
    if np.isfinite(x).all() and np.isfinite(y).all():
        try:
            return moving_block_bootstrap_diff(x, y)
        except:
            return np.nan
    return np.nan

results = Parallel(n_jobs=-1)(
    delayed(bootstrap_p)(i, j, base_data.values, exp_data.values)
    for i in range(base_data.shape[1])
    for j in range(base_data.shape[2])
)
p_bootstrap_array = np.reshape(results, (base_data.shape[1], base_data.shape[2]))
p_bootstrap_da = xr.DataArray(p_bootstrap_array, coords=[("lev", lev), ("lat", lat)])

# Masks
mask_ttest = p_ttest_da < 0.05
mask_wilcox = p_wilcox_da < 0.05
mask_boot = p_bootstrap_da < 0.05

# Plot and save
fig, axs = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
titles = ["Paired t-test", "Wilcoxon test", "Moving block bootstrap"]
for ax, mask, title in zip(axs, [mask_ttest, mask_wilcox, mask_boot], titles):
    im = ax.contourf(mask.lat, mask.lev, mask, levels=1, colors=["white", "black"])
    ax.set_title(title)
    ax.set_xlabel("Latitude")
    ax.set_ylabel("Level")
    ax.invert_yaxis()
fig.suptitle("Significance (p < 0.05) in base vs snow for N_AIS", fontsize=16)
plt.tight_layout()
output_path = "N_AIS_significance_panel.png"
plt.savefig(output_path, dpi=300)
plt.close()
