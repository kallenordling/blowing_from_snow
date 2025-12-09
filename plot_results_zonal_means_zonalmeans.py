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
import seaborn as sns
import cartopy.crs as ccrs
import matplotlib.colors as mcolors
from statsmodels.stats.multitest import fdrcorrection
import scipy.stats as stats

def select_season(ds, season="Annual"):

	if "time" not in ds.dims:
		raise ValueError("Dataset must have a 'time' dimension.")

	if season.lower() == "summer":
		months = [6, 7, 8]  # June, July, August
	elif season.lower() == "winter":
		months = [12, 1, 2]  # December, January, February
	else:
		return ds
	return ds.sel(time=ds.time.dt.month.isin(months))

def get_closest_point_data(dataset, lat, lon):
	lat_diff = np.abs(dataset['lat'] - lat)
	lon_diff = np.abs((dataset['lon']+180) - (lon+180))
        
	lat_idx = lat_diff.argmin().item()
	lon_idx = lon_diff.argmin().item()

	closest_data = dataset.sel(lat=dataset['lat'][lat_idx], lon=dataset['lon'][lon_idx])
	return closest_data,dataset['lat'][lat_idx],dataset['lon'][lon_idx]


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
		stats.wilcoxon,
		exp, base,
		input_core_dims=[["time"], ["time"]],
		output_core_dims=[[], []],
		vectorize=True,
		dask="parallelized",  # optional if using dask-backed arrays
		output_dtypes=[float, float]
		)
	sig=pval < 0.05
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

def paired_bootstrap_mean_and_p(x1, x2, n_boot=5000):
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
    
def moving_block_bootstrap(x1, x2, block_length=12, n_bootstrap=1000):
	n = len(x1)
	n_blocks = n - block_length + 1
	indices = np.arange(n_blocks)
    
	diffs = []
	for _ in range(n_bootstrap):
		starts = np.random.choice(indices, size=n // block_length, replace=True)
		idxs = np.concatenate([np.arange(s, s+block_length) for s in starts])
		idxs = idxs[:n]  # truncate to length n
		diff = np.mean(x2[idxs] - x1[idxs])
		diffs.append(diff)
    
	diffs = np.array(diffs)
	mean_diff = np.mean(x2 - x1)
	p_value = np.mean(np.abs(diffs) >= np.abs(mean_diff))
	return mean_diff, p_value
	
def xr_paired_block_bootstrap(base, exp, dim='time', block_length=3, n_bootstrap=1000, seed=None):
	def _bootstrap_func(b, e):
		return moving_block_bootstrap(b, e, block_length, n_bootstrap)

	# Apply function over all non-time dimensions
	out = xr.apply_ufunc(
		_bootstrap_func,
		base,
		exp,
		input_core_dims=[['time'], ['time']],
		output_core_dims=[[], []],
		vectorize=True,
		dask='parallelized',
		output_dtypes=[float, float]
	)
    
	return xr.Dataset({'mean_diff': out[0], 'p_value': out[1]})


def xr_wilcoxon(exp: xr.DataArray, base: xr.DataArray) -> xr.DataArray:
    """
    Perform Wilcoxon signed-rank test between two xarray DataArrays with dimensions (time, lat, lev).
    
    Parameters:
    - exp: xarray.DataArray (experimental run)
    - base: xarray.DataArray (control run)

    Returns:
    - p_values: xarray.DataArray with shape (lat, lev)
    """
    # Ensure same shape and aligned
    exp, base = xr.align(exp, base)

    def _wilcoxon_test(x, y):
        if np.all(np.isfinite(x)) and np.all(np.isfinite(y)):
            try:
                # Must be 1D arrays with enough unique nonzero differences
                stat, p = stats.wilcoxon(x, y, zero_method='wilcox', correction=False)
                return p
            except:
                return np.nan
        else:
            return np.nan

    # Apply over lat and lev, along time
    p_values = xr.apply_ufunc(
        _wilcoxon_test,
        exp,
        base,
        input_core_dims=[['time'], ['time']],
        output_core_dims=[[]],
        vectorize=True,
        dask='parallelized',
        output_dtypes=[float],
    )

    return p_values

path="/fmi/scratch/project_2001927/nordlin1/TM5/TM5"
number=['N_AII','N_AIS',"N_ACI","N_ACS","N_COI",'N_COS']
number=['N_AIS',"N_ACS"]
ccn=["CCN0.05",'CCN0.10','CCN0.20','CCN0.30','CCN0.50','CCN0.70','CCN1.00','CCN1.40']
ccn=['CCN0.30']
mass=['M_SSACS','M_SSCOS']
list_v={'number':[number,1,2,10,"Particle number concentration 1/cm3"],'ccn':[ccn,2,4,6,"CNN concentration 1/cm3"]}#,'mass':[mass,1,2,1]}
list_v={'number':[number,1,2,10,"Particle number concentration 1/cm3"],'ccn':[ccn,1,1,1,"CNN concentration 1/cm3"]}
#list_v={'ccn':[ccn,1,1,1,"CNN concentration 1/cm3"]}
#v=['emiss_ss']
base=xr.open_dataset(path+"/base_selvar_zonmean.nc").mean('lon')#[var]#.groupby('time.week').mean().load()
exp=xr.open_dataset(path+"/snow_selvar_zonmean.nc").mean('lon')#[var]#.groupby('time.week').mean().load()

titles={'N_AIS':'Aitken mode',"N_ACS":'Accumulation mode','CCN0.30':'CCN 0.3 supersaturation'}

plt.rcParams.update({
	    'font.size': 24,            # Base font size
	    'axes.titlesize': 26,       # Title font size
	    'axes.labelsize': 24,       # Axes labels
	    'xtick.labelsize': 22,      # X-axis tick labels
	    'ytick.labelsize': 22,      # Y-axis tick labels
	    'legend.fontsize': 22,      # Legend font size
	    'figure.titlesize': 28      # Overall figure title
})

#¤make colormap
colors = sns.color_palette("vlag", as_cmap=False, n_colors=256)
cmap = mcolors.LinearSegmentedColormap.from_list(
    "custom_diverging",
    [colors[0], "white", colors[-1]],  # blue → white → red
    N=21
)
labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)', '(g)', '(h)']
# Normalize with white centered at 0
norm1 = mcolors.TwoSlopeNorm(vmin=-18, vcenter=0, vmax=18)
norm2 = mcolors.TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3)
norm3 = mcolors.TwoSlopeNorm(vmin=-6, vcenter=0, vmax=6)
for s in ['Annual']:#['summer','winter','Annual']:
	base_=select_season(base,s)#.mean('time')
	exp_=select_season(exp,s)#.mean('time')
	for name,lst in list_v.items():
		v=lst[0]
		matplotlib.rcParams.update({'font.size': 28})
		fig, axs = plt.subplots(lst[1], lst[2], figsize=(20, 15))
		try:
			ax=axs.flatten()
		except:
			print("only one plot")
			ax=[]
			ax.append(axs)
		for i,var in enumerate(v):
			if var == "N_AIS":
				norm=norm2
			if var == "N_ACS":
				norm=norm1
			else:
				norm=norm3
			print(s,name,var)
			tmp_base_t=base_[var].load()
			tmp_exp_t=exp_[var].load()
			tmp_base = tmp_base_t.mean('time')
			tmp_exp = tmp_exp_t.mean('time')
			lat=tmp_base.lat.data
			lev=tmp_base.lev.data
			#pvals = xr_wilcoxon(tmp_exp_t, tmp_base_t)
			#
			#out = xr_paired_block_bootstrap(tmp_exp_t, tmp_base_t, dim='time', block_length=3, n_bootstrap=1000)
			#print(out)
			#pvals=out['p_value']
			
			
			p_wilcox = np.full_like(tmp_base.values, np.nan)
			print(tmp_exp_t.data.shape)
			for ii in range(tmp_exp_t.shape[1]):
				for jj in range(tmp_exp_t.shape[2]):
					try:
						stat, p = stats.wilcoxon(tmp_exp_t[:, ii, jj], tmp_base_t[:, ii, jj])
						p_wilcox[ii, jj] = p
					except:
						pass
						
			pvals = xr.DataArray(p_wilcox, coords=[("lev", lev), ("lat", lat)])

			flat_pvals = pvals.values.flatten()
			rej, _ = fdrcorrection(flat_pvals, alpha=0.000001)
			fdr_mask = rej.reshape(pvals.shape)	
			if var in number:# ["N_ACI","N_ACS","N_COI",'N_COS']:
				tmp_base=tmp_base*1e-6
				tmp_exp=tmp_exp*1e-6
			if var in ['M_SSACS','M_SSCOS']:
				tmp_base=tmp_base*1e9
				tmp_exp=tmp_exp*1e9				
			ds=tmp_exp-tmp_base

			im=ds.plot(ax=ax[i],cmap=cmap,norm=norm)
			ds_arctic = ds.sel(lat=ds.lat >= 60)
			max_arctic = ds_arctic.max().item()
			print("Max value in Arctic region:", max_arctic)

			# Antarctic: lat ≤ -66.5
			ds_antarctic = ds.sel(lat=ds.lat <= -60)
			max_antarctic = ds_antarctic.max().item()
			print("Max value in Antarctic region:", max_antarctic)

			#print("Min p-value:", np.nanmin(pvals.values))
			#print("Max p-value:", np.nanmax(pvals.values))
			#print("Significant count (raw):", np.sum(pvals.values < 0.05))
			#ax[i].plot(
			#	lat_s, lev_s,
			#	'k.', markersize=1, label="Significant"
			#)
			lats=pvals.lat
			levs=pvals.lev
			y, x = np.where(fdr_mask)
			#ax[i].scatter(lats[x], levs[y], color='k', s=1, marker='o', alpha=0.7)
			im.colorbar.set_label("1/cm3")
			ax[i].set_title(titles[var])
			ax[i].set_xlabel('Lat')
			ax[i].text(0.15, 0.95, labels[i], transform=ax[i].transAxes,
			ha='right', va='top', fontsize=35, fontweight='bold')
			#ax2.legend()
		plt.suptitle(s)
		plt.subplots_adjust(left=0.05, right=0.95, bottom=0.2, top=0.90, wspace=0.24, hspace=0.4)
		#cbar_ax = fig.add_axes([0.01, 0.07, 0.98, 0.08])  # Position: [left, bottom, width, height]
		#fig.colorbar(im, cax=cbar_ax, orientation="horizontal", label=lst[4])

		plt.savefig('figures/zonal_means/particle_conc_zonalmean_'+name+'_'+s+'.png')

