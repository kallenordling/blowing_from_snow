import numpy as np 

from scipy.special import erf

import matplotlib.pyplot as plt 

#import netCDF4 as nc 
#from mpl_toolkits.basemap import Basemap
import xarray as xr
import matplotlib as mpl
import matplotlib
from matplotlib.colors import LogNorm
import pandas as pd
import datetime
import os
#from xclim import ensembles
import glob
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from statsmodels.stats.multitest import multipletests
from scipy.stats import ttest_ind
from matplotlib.colors import ListedColormap, BoundaryNorm
import seaborn as sns
from statsmodels.stats.multitest import fdrcorrection
from scipy.stats import ttest_rel

def sample_blocks(n_blocks, block_size, n_draws):
	block_starts = np.random.randint(0, n_blocks, size=n_draws)
	indices = np.concatenate([np.arange(s, s + block_size) for s in block_starts])
	return indices[:n_draws * block_size]

def calcmean(ds):
	if 'latitude' in ds.coords:
		ds = ds.rename({'latitude':'lat'})
	if 'longitude' in ds.coords:
		ds = ds.rename({'longitude':'lon'})
	weights = np.cos(np.deg2rad(ds.lat))	
	ds_weighted = ds.weighted(weights)
	return ds_weighted.mean(("lon", "lat")).values

def select_season(data, season):
	print(data)
	if 'time' not in data.coords:
		raise ValueError("Input data must have a 'time' coordinate.")

	# Define month ranges
	if season.lower() == 'winter':
		months = [12, 1, 2]
	elif season.lower() == 'summer':
		months = [6, 7, 8]
	else:
		return data

	return data.sel(time=data['time.month'].isin(months))
	
def calcsig(exp,base):
	'''
	time, lat, lon = len(exp.time), len(exp.lat), len(exp.lon)
	block_size = 5  # block length for MBB
	B = 100        # number of bootstrap iterations
	n_blocks = time - block_size + 1
	boot_diffs = np.zeros((B, lat, lon))
	mean_diff_obs = exp.mean(axis=0) - base.mean(axis=0)
	mean_diff_obs = np.array(mean_diff_obs)
	for b in range(B):
		# Combine base and exp for null hypothesis
		combined = np.concatenate([base, exp], axis=0)  # shape: (2*time, lat, lon)
			# Sample with MBB for base and exp separately
		base_idx = sample_blocks(2*time - block_size + 1, block_size, time // block_size)
		exp_idx  = sample_blocks(2*time - block_size + 1, block_size, time // block_size)
		fake_base = combined[base_idx]
		fake_exp  = combined[exp_idx]
		# Compute test statistic
		boot_diffs[b] = fake_exp.mean(axis=0) - fake_base.mean(axis=0)
	print("boot_diffs shape:", boot_diffs.shape)
	print("mean_diff_obs shape:", mean_diff_obs.shape)
	print(mean_diff_obs[None, :, :].shape)
	p_vals = np.mean(np.abs(boot_diffs) >= np.abs(mean_diff_obs[None, :, :]), axis=0)
	#p_vals = np.minimum(

      	#        2 * np.minimum(
	
        #                (boot_diffs < 0).mean(axis=0),  # P(bootstrap_diff < 0)

        #                (boot_diffs > 0).mean(axis=0)   # P(bootstrap_diff > 0)
        #        ), 1)
	# FDR correction (Benjamini-Hochberg)
	p_flat = p_vals.flatten()
	_, p_fdr_flat, _, _ = multipletests(p_flat, alpha=0.05, method='fdr_bh')
	p_fdr = p_fdr_flat.reshape(lat, lon)
	sig=p_vals < 0.05
	return sig,p_vals
	'''
	tstat, pval = xr.apply_ufunc(
		ttest_ind,
		exp, base,
		input_core_dims=[["time"], ["time"]],
		output_core_dims=[[], []],
		vectorize=True,
		dask="parallelized",  # optional if using dask-backed arrays
		output_dtypes=[float, float]
		)
	sig=pval < 0.1
	return sig,pval 
	
def bootstrap_mean_diff(x1, x2, n_boot=5000, alpha=0.05):
    """Bootstrap mean difference between two time series and test significance."""
    if np.any(np.isnan(x1)) or np.any(np.isnan(x2)):
        return np.nan

    diff = x2 - x1  # Paired difference
    observed_mean = np.mean(diff)

    # Bootstrap the mean of the differences
    boot_means = np.array([
        np.mean(np.random.choice(diff, size=diff.shape[0], replace=True))
        for _ in range(n_boot)
    ])

    lower, upper = np.percentile(boot_means, [100*alpha/2, 100*(1 - alpha/2)])
    significant = lower > 0 or upper < 0
    
    actual_mean = np.mean(diff)
    p_value = np.mean(np.abs(boot_means) >= np.abs(actual_mean))    


    
    return np.mean(diff), significant,  p_value


def fdr(pvals):
	pvals_flat = pvals.values.ravel()
	valid = ~np.isnan(pvals_flat)
	pvals_valid = pvals_flat[valid]
	print(pvals_valid)
	# Apply Benjamini-Hochberg FDR correction
	rej, pvals_corr = fdrcorrection(pvals_valid, alpha=0.05)

	# Map corrected significance back to original shape
	rej_full = np.full_like(pvals_flat, False, dtype=bool)
	rej_full[valid] = rej
	rej_mask = rej_full.reshape(pvals.shape)

	# Wrap as DataArray for plotting
	significant_fdr = xr.DataArray(rej_mask, coords=pvals.coords, dims=pvals.dims)
	sig = significant_fdr.where(significant_fdr, drop=True)
	return sig

def paired_bootstrap_mean_and_p(x1, x2, n_boot=100):
    """Paired bootstrap test for x2 - x1; returns mean diff and p-value."""
    if np.any(np.isnan(x1)) or np.any(np.isnan(x2)):
        return np.nan, np.nan
    diff = x2 - x1
    obs_mean = np.mean(diff)
    boot_means = np.array([
        np.mean(np.random.choice(diff, size=len(diff), replace=True))
        for _ in range(n_boot)
    ])
    p_val = np.mean(np.abs(boot_means) >= np.abs(obs_mean))
    return obs_mean, p_val



def fdr_mask(pvals, alpha=0.05):
    pvals_flat = pvals.values.ravel()
    valid = ~np.isnan(pvals_flat)
    pvals_valid = pvals_flat[valid]

    rej, _ = fdrcorrection(pvals_valid, alpha=alpha)

    # Reshape to original dimensions
    sig_mask_flat = np.full_like(pvals_flat, False, dtype=bool)
    sig_mask_flat[valid] = rej
    sig_mask = sig_mask_flat.reshape(pvals.shape)

    return xr.DataArray(sig_mask, coords=pvals.coords, dims=pvals.dims)

def xr_paired_block_bootstrap(ds1, ds2, dim='time', block_length=3, n_bootstrap=1000, seed=None):
    """
    Apply paired block bootstrap test over xarray DataArrays.

    Parameters:
    -----------
    ds1 : xr.DataArray
        First dataset (e.g., with blowing snow).
    ds2 : xr.DataArray
        Second dataset (e.g., without blowing snow).
    dim : str
        Name of the time dimension.
    block_length : int
        Length of the moving block.
    n_bootstrap : int
        Number of bootstrap samples.
    seed : int or None
        Random seed.

    Returns:
    --------
    mean_diff : xr.DataArray
        Mean difference (ds1 - ds2) over time.
    pvals : xr.DataArray
        Two-tailed p-values at each grid point.
    """

    def bootstrap_func(x, y):
        if seed is not None:
            np.random.seed(seed)

        d_obs = x - y
        mean_diff = np.mean(d_obs)

        T = len(d_obs)
        if T < block_length:
            return np.nan, np.nan

        blocks = [d_obs[i:i+block_length] for i in range(T - block_length + 1)]
        n_blocks = T // block_length

        boot_means = []
        for _ in range(n_bootstrap):
            sample = np.concatenate([
                blocks[np.random.randint(0, len(blocks))] for _ in range(n_blocks)
            ])
            boot_means.append(np.mean(sample[:T]))  # truncate to original length

        boot_means = np.array(boot_means)
        p_val = np.mean(np.abs(boot_means) >= np.abs(mean_diff))

        return mean_diff, p_val

    # Apply function over all non-time dimensions
    results = xr.apply_ufunc(
        bootstrap_func,
        ds1,
        ds2,
        input_core_dims=[[dim], [dim]],
        output_core_dims=[[], []],
        vectorize=True,
        dask='parallelized',
        output_dtypes=[float, float]
    )

    mean_diff, pvals = results
    return mean_diff, pvals


titles_var = {
    "strc": "Surface net thermal \n radiation, clear sky",
    "ssr": "Surface net\n solar radiation",
    "str": "Surface net\n thermal radiation",
    "ssrc": "Surface net\n solar radiation, clear sky",
    "cloud solar": "cloud solar",
    "cloud thermal": "cloud thermal",
}
labels = [['(a)', '(b)', '(c)'],
          ['(d)', '(e)', '(f)'],
          [ '(g)', '(h)','(i)']]

# column index, line style, label key
axis = {
    'ssr':          [0, '-',  'Solar'],
    'str':          [0, '--', 'Thermal'],
    'strc':         [1, '--', 'Thermal'],
    'ssrc':         [1, '-',  'Solar'],
    'cloud solar':  [2, '-',  'Solar'],
    'cloud thermal':[2, '--', 'Thermal'],
}

titles_col = {'0': 'Surface NET', '1': 'Surface Clear-sky', '2': 'Surface Cloud'}
matplotlib.rcParams.update({'font.size': 25})

os.makedirs("figures/zonal_means", exist_ok=True)

os.makedirs("figures/zonal_means", exist_ok=True)

ARCTIC_LAT_MIN = 60.0

for s in ['winter', 'summer', 'annual']:

    # For each column (0,1,2) store SW, LW, Net
    fields = {
        '0': {'SW': None, 'LW': None, 'Net': None},
        '1': {'SW': None, 'LW': None, 'Net': None},
        '2': {'SW': None, 'LW': None, 'Net': None},
    }

    # ---- COMPUTE FIELDS (EXP - BASE) FOR SW / LW / CLOUD ----
    for ind, i in enumerate(['ssr', 'str', 'strc', 'ssrc', 'cloud solar', 'cloud thermal']):

        if i == "cloud solar":
            # all-sky and clear-sky SW
            exp_all   = xr.open_dataset("./ec_data/exp_ssr.nc")['ssr']
            exp_clear = xr.open_dataset("./ec_data/exp_ssrc.nc")['ssrc']
            base_all  = xr.open_dataset("./ec_data/base_ssr.nc")['ssr']
            base_clear= xr.open_dataset("./ec_data/base_ssrc.nc")['ssrc']

            # apply season selection
            exp_all   = select_season(exp_all,   s)
            exp_clear = select_season(exp_clear, s)
            base_all  = select_season(base_all,  s)
            base_clear= select_season(base_clear,s)

            # cloud radiative effect
            exp  = exp_all  - exp_clear
            base = base_all - base_clear

        elif i == "cloud thermal":
            # all-sky and clear-sky LW
            exp_all   = xr.open_dataset("./ec_data/exp_str.nc")['str']
            exp_clear = xr.open_dataset("./ec_data/exp_strc.nc")['strc']
            base_all  = xr.open_dataset("./ec_data/base_str.nc")['str']
            base_clear= xr.open_dataset("./ec_data/base_strc.nc")['strc']

            # apply season selection
            exp_all   = select_season(exp_all,   s)
            exp_clear = select_season(exp_clear, s)
            base_all  = select_season(base_all,  s)
            base_clear= select_season(base_clear,s)

            # cloud radiative effect
            exp  = exp_all  - exp_clear
            base = base_all - base_clear

        else:
            # direct all-sky / clear-sky variables
            exp  = xr.open_dataset(f"./ec_data/exp_{i}.nc")[i]
            base = xr.open_dataset(f"./ec_data/base_{i}.nc")[i]

            exp  = select_season(exp,  s)
            base = select_season(base, s)

        # EXP - BASE ⇒ ERF component at surface, time mean
        F = (exp - base).mean('time')  # dims: lat, lon

        # Ensure standard names
        if 'latitude' in F.coords:
            F = F.rename({'latitude': 'lat'})
        if 'longitude' in F.coords:
            F = F.rename({'longitude': 'lon'})

        # Restrict to Arctic (lat >= 60N)
        F_arctic = F.where(F['lat'] >= ARCTIC_LAT_MIN, drop=True)

        col_idx, linestyle, label_key = axis[i]   # label_key is 'Solar' or 'Thermal'
        col_key = str(col_idx)

        # Map 'Solar' / 'Thermal' to SW / LW
        comp = 'SW' if label_key == 'Solar' else 'LW'

        if fields[col_key][comp] is None:
            fields[col_key][comp] = F_arctic.copy(deep=True)
        else:
            fields[col_key][comp] = fields[col_key][comp] + F_arctic

    # Compute NET = SW + LW per column
    for col_key in ['0', '1', '2']:
        sw_field = fields[col_key]['SW']
        lw_field = fields[col_key]['LW']
        if (sw_field is not None) and (lw_field is not None):
            fields[col_key]['Net'] = sw_field + lw_field

    # ---- PLOT: 3x3 (rows: Net, SW, LW; cols: Surface NET, Clear-sky, Cloud) ----
    # ---- PLOT: 3x3 (rows: Net, SW, LW; cols: Surface NET, Clear-sky, Cloud) ----
    fig, ax = plt.subplots(
        3, 3,
        figsize=(35, 24),
        subplot_kw={'projection': ccrs.NorthPolarStereo()}
    )

    row_names = ['Net', 'SW', 'LW']
    last_im = None

    # ---------- DISCRETE COLORMAP SETUP ----------
    # Find GLOBAL min/max across all fields so colors are consistent
    all_values = []
    for col_key in ['0', '1', '2']:
        for comp in ['Net', 'SW', 'LW']:
            da = fields[col_key][comp]
            if da is not None:
                all_values.append(da.values)

    if len(all_values) > 0:
        global_min = np.nanmin(all_values)
        global_max = np.nanmax(all_values)
    else:
        global_min, global_max = -1, 1

    # Force symmetric limits around zero so white is centered
    vmax = 3.5#max(abs(global_min), abs(global_max))
    vmin = -vmax

    # Number of discrete bins
    N = (6+1)*6

    # Discrete coolwarm colormap
    base_cmap = plt.get_cmap("coolwarm")
    colors = base_cmap(np.linspace(0, 1, N))

    # Set MIDDLE BIN TO PURE WHITE
    mid = N // 2
    colors[mid] = np.array([1.0, 1.0, 1.0, 1.0])  # RGBA for pure white
    colors[mid-1] = np.array([1.0, 1.0, 1.0, 1.0])  # RGBA for pure white
    cmap_discrete = ListedColormap(colors)

    # Define boundaries for the bins
    bounds = np.linspace(vmin, vmax, N + 1)
    norm = BoundaryNorm(bounds, cmap_discrete.N)
    # ---------------------------------------------

    for row_idx, comp_name in enumerate(row_names):
        for col_idx in range(3):
            data = fields[str(col_idx)][comp_name]
            if data is None:
                ax[row_idx, col_idx].set_visible(False)
                continue

            lon2d, lat2d = np.meshgrid(data['lon'], data['lat'])

            # Discrete map plotting
            im = ax[row_idx, col_idx].pcolormesh(
                lon2d,
                lat2d,
                data,
                transform=ccrs.PlateCarree(),
                shading='nearest',
                cmap=cmap_discrete,
                norm=norm
            )
            last_im = im

            ax[row_idx, col_idx].set_extent(
                [-180, 180, ARCTIC_LAT_MIN, 90],
                crs=ccrs.PlateCarree()
            )
            ax[row_idx, col_idx].coastlines()
            ax[row_idx, col_idx].add_feature(cfeature.LAND, zorder=0)
            ax[row_idx, col_idx].gridlines(draw_labels=False, linestyle='--', alpha=0.4)

            # Column titles on top row
            if row_idx == 0:
                ax[row_idx, col_idx].set_title(
                    f"{labels[col_idx][row_idx]} {titles_col[str(col_idx)]}",
                    ha="right"
                )
            else:
                ax[row_idx, col_idx].set_title(
                    f"{labels[col_idx][row_idx]} {titles_col[str(col_idx)]}",
                    ha="right"
                )
            # Row label (NET / SW / LW)
            if col_idx == 0:
                ax[row_idx, col_idx].text(
                    -0.1, 0.5,
                    comp_name,
                    transform=ax[row_idx, col_idx].transAxes,
                    rotation=90,
                    va='center',
                    ha='right',
                    fontsize=24
                )

    # ---- Shared colorbar ----
    if last_im is not None:
        cbar_ax = fig.add_axes([0.25, 0.06, 0.5, 0.02])  
        cbar = fig.colorbar(
            last_im,
            cax=cbar_ax,
            orientation="horizontal",
            fraction=0.05,
            pad=0.25,
            ticks=[-3.5,-3,-2.5,-2,-1.5,-1,-0.5,0,0.5,1,1.5,2,2.5,3,3.5]
        )
        cbar.set_label("W/m²")

    plt.suptitle(f"{s.capitalize()} – Surface radiative forcing (EXP - BASE, 60–90°N)")

    plt.subplots_adjust(
        left=0.05, right=0.95,
        bottom=0.12, top=0.9,
        wspace=0.05, hspace=0.1
    )

    plt.savefig(f"figures/zonal_means/forcing_surface_{s}_arctic_maps_3x3.png")
    plt.close(fig)



