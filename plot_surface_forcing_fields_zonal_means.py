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

	
norm = mcolors.TwoSlopeNorm(vmin=-0.2, vcenter=0, vmax=0.2)
bbox_props = dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", alpha=0.8)
# Create 10 colors for negative, white for 0, and 10 colors for positive
neg_colors = plt.cm.RdBu_r(np.linspace(0.0, 0.5, 10))
pos_colors = plt.cm.RdBu_r(np.linspace(0.5, 1.0, 10))
colors = np.vstack([neg_colors, [1, 1, 1, 1], pos_colors])  # white in middle
colors={'Solar':'blue','Thermal':'orange','Net':'green'}
# Custom colormap
cmap = ListedColormap(colors)

# Set levels from -0.2 to 0.2 with 21 bins
levels = np.linspace(-2, 2, 21 + 1)  # 22 boundaries for 21 bins

# Discrete norm
#norm = BoundaryNorm(levels, ncolors=cmap.N, clip=True)

colors = sns.color_palette("vlag", as_cmap=False, n_colors=256)
cmap = mcolors.LinearSegmentedColormap.from_list(
    "custom_diverging",
    [colors[0], "white", colors[-1]],  # blue → white → red
    N=21
)

# Normalize with white centered at 0
#norm1 = mcolors.TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2)
#norm2 = mcolors.TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3)
#norm3 = mcolors.TwoSlopeNorm(vmin=-6, vcenter=0, vmax=6)
colors={'Solar':'blue','Thermal':'orange','Net':'green'}

titles={"strc" : "Surface net thermal \n radiation, clear sky",
"ssr" : "Surface net\n solar radiation",
"str" : "Surface net\n thermal radiation",
"ssrc" : "Surface net\n solar radiation, clear sky",
'cloud solar':'cloud solar',
'cloud thermal':'cloud thermal'}
matplotlib.rcParams.update({'font.size': 25})
labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)', '(g)', '(h)']
axis={'ssr':[0,'-','Solar'],'str':[0,'--','Thermal'],'strc':[1,'--','Thermal'],'ssrc':[1,'-','Solar'],'cloud solar':[2,'-','Solar'],'cloud thermal':[2,'--','Thermal']}
sums={'0':0,'1':0,'2':0}
titles={'0':'Surface NET','1':'Surface Clear-sky','2':'Surface Cloud'}
for s in ['winter','summer','annual']:
	colors={'Solar':'blue','Thermal':'orange','Net':'green'}
	sums={'0':0,'1':0,'2':0}
	fig, ax = plt.subplots(1,3,figsize=(35, 16),sharex=True,sharey=True)#, subplot_kw={'projection': ccrs.PlateCarree()})
	ax = ax.flatten()
	#(tsr_pert + ttr_pert) - (tsr_ctrl + ttr_ctrl)
	for ind,i in enumerate(['ssr','str','strc','ssrc','cloud solar','cloud thermal']):
		if i == "cloud solar":
			exp_all=xr.open_dataset("./ec_data/exp_ssr.nc")['ssr']#
			exp_clear=xr.open_dataset("./ec_data/exp_ssrc.nc")['ssrc']#
			base_all=xr.open_dataset("./ec_data/base_ssr.nc")['ssr']#
			base_clear=xr.open_dataset("./ec_data/base_ssrc.nc")['ssrc']#
			exp=exp_all-exp_clear
			base=base_all-base_clear
		elif i == "cloud thermal":
		
			exp_all=xr.open_dataset("./ec_data/exp_str.nc")['str']#
			exp_clear=xr.open_dataset("./ec_data/exp_strc.nc")['strc']#
			base_all=xr.open_dataset("./ec_data/base_str.nc")['str']#
			base_clear=xr.open_dataset("./ec_data/base_strc.nc")['strc']#
			exp=exp_all-exp_clear
			base=base_all-base_clear
		else:
			exp=xr.open_dataset("./ec_data/exp_"+i+".nc")[i]#.mean('time')
			base=xr.open_dataset("./ec_data/base_"+i+".nc")[i]#.mean('time')
			
		exp = select_season(exp, s)
		base = select_season(base, s)


		print(exp)
		print(base)
		F=exp-base
		F=F.mean('time')
		print(F)


		# FDR correction (Benjamini-Hochberg)


		#mean_diff, pvals = xr_paired_block_bootstrap(exp, base, dim='time', block_length=3, n_bootstrap=1000)
		#significant_fdr = fdr_mask(pvals, alpha=0.05)
		zon_mean=F.mean('lon')
		sums[str(axis[i][0])] += zon_mean
		ax[axis[i][0]].plot(zon_mean.lat,zon_mean,linewidth=8,linestyle='-',label=axis[i][2],color=colors[axis[i][2]])
		#im=F.plot(ax=ax[ind], transform=ccrs.PlateCarree(),add_colorbar=False,cmap=cmap, norm=norm1)
		#sig = significant_fdr.where(significant_fdr, drop=True)
		#lat_s = sig.lat.values
		#lon_s = sig.lon.values
		#print(sig)
		#print("Min p-value:", np.nanmin(pvals.values))
		#print("Max p-value:", np.nanmax(pvals.values))
		#print("Significant count (raw):", np.sum(pvals.values < 0.05))
		#ax[i].plot(
		#		lat_s, lon_s,
		#		'k.', markersize=1, label="Significant"
		#)
		#mean=calcmean(F)
		#t_stat, p_value = ttest_rel(calcmean(exp), calcmean(base))
		#addition=""
		#if p_value < 0.05:
		#	addition="*"
		#ax[ind].text(
		#    0.99, 0.15,
		#    f"{mean:.2f}"+addition,
		#    transform=ax[ind].transAxes,
		#    fontsize=35,
		#    verticalalignment='top',
		#    horizontalalignment='right',
		#    bbox=bbox_props)
		
		#ax[axis[i][0]].text(0.1, 0.95, labels[axis[i][0]], transform=ax[axis[i][0]].transAxes,
		#	ha='right', va='top', fontsize=35, fontweight='bold')
	    
	#ax.set_title("Mosaic Track")

		# Add map features
		#ax[ind].add_feature(cfeature.LAND, edgecolor='black')
		#ax[ind].add_feature(cfeature.COASTLINE)
		#ax[ind].gridlines(draw_labels=True)
		#ax[ind].set_extent([-180, 180, -90, 90], ccrs.PlateCarree())
		#ax[axis[i][0]].set_title(titles[i])
		ax[axis[i][0]].grid(True)

	#cbar_ax = fig.add_axes([0.01, 0.06, 0.98, 0.08])  # Position: [left, bottom, width, height]
	#fig.colorbar(im, cax=cbar_ax, orientation="horizontal", label=" w/m2")

	#plt.tight_layout()
	for i in range(0,3):
		ax[i].plot(zon_mean.lat,sums[str(i)],linewidth=8,label="Net",color='green')
		ax[i].axhline(y=0, color="k", linestyle="--", linewidth=8)
		ax[i].set_title(labels[i]+" "+titles[str(i)],ha="right")
		ax[i].set_xticks(np.arange(-90, 91, 20))
		ax[i].set_ylabel("W/m2")		
	ax[i].legend()
	plt.suptitle(s)
	plt.subplots_adjust(left=0.05, right=0.95, bottom=0.15, top=0.85, wspace=0.1, hspace=0.3)
	plt.savefig("figures/zonal_means/forcing_surface_"+s+".png")

