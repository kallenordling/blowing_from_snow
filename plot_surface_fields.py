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
import cartopy.feature as cfeature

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

path="./"
number=['N_AII','N_AIS',"N_ACI","N_ACS","N_COI",'N_COS']
number=['N_AIS',"N_ACS"]
ccn=["CCN0.05",'CCN0.10','CCN0.20','CCN0.30','CCN0.50','CCN0.70','CCN1.00','CCN1.40']
ccn=['CCN0.30']
mass=['M_SSACS','M_SSCOS']
list_v={'number':[number,1,2,10,"Particle number concentration 1/cm3"],'ccn':[ccn,2,4,6,"CNN concentration 1/cm3"]}#,'mass':[mass,1,2,1]}
list_v={'number':[number,1,2,10,"Particle number concentration 1/cm3"],'ccn':[ccn,1,1,1,"CNN concentration 1/cm3"]}
list_v={'ccn':[ccn,1,1,1,"CNN concentration 1/cm3"],'number':[number,1,2,10,"Particle number concentration 1/cm3"]}
variables=['N_AIS',"N_ACS",'CCN0.30']
#v=['emiss_ss']
base=xr.open_dataset(path+"/base_monmean.nc").sel(lev=1)#[var]#.groupby('time.week').mean().load()
exp=xr.open_dataset(path+"/snow_monmean.nc").sel(lev=1)#[var]#.groupby('time.week').mean().load()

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

# Normalize with white centered at 0
norm1 = mcolors.TwoSlopeNorm(vmin=-18, vcenter=0, vmax=18)
norm2 = mcolors.TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3)
norm3 = mcolors.TwoSlopeNorm(vmin=-6, vcenter=0, vmax=6)


for s in ['Annual']:
	matplotlib.rcParams.update({'font.size': 28})
	fig, axs = plt.subplots(1, 3, figsize=(35, 8), subplot_kw={'projection': ccrs.PlateCarree()})
	ax=axs.flatten()
	base_=select_season(base,s)#.mean('time')
	exp_=select_season(exp,s)#.mean('time')
	for i,var in enumerate(variables):
			if var == "N_AIS":
				norm=norm2
			if var == "N_ACS":
				norm=norm1
			else:
				norm=norm3
			print(s,var)
			tmp_base_t=base_[var].load()
			tmp_exp_t=exp_[var].load()
			tmp_base = tmp_base_t.mean('time')
			tmp_exp = tmp_exp_t.mean('time')


			mean_diff, pvals = xr_paired_block_bootstrap(tmp_exp_t, tmp_base_t, dim='time', block_length=3, n_bootstrap=10000)
	
			significant_fdr = fdr_mask(pvals, alpha=0.05)
			#print(lat_s)
			if var in number:# ["N_ACI","N_ACS","N_COI",'N_COS']:
				tmp_base=tmp_base*1e-6
				tmp_exp=tmp_exp*1e-6
				
			ds=tmp_exp-tmp_base
			zon_mean=ds.mean('zonal')
			print(ds.attrs)
			ax[i].plot(ds.lat,zon_mean)
			#im=ds.plot(ax=ax[i],cmap=cmap,norm=norm,cbar_kwargs={"orientation": "horizontal", "label": "1/cm3"})
			#sig = significant_fdr.where(significant_fdr, drop=True)
			#lat_s = sig.lat.values
			#lon_s = sig.lon.values
			print(sig)
			print("Min p-value:", np.nanmin(pvals.values))
			print("Max p-value:", np.nanmax(pvals.values))
			print("Significant count (raw):", np.sum(pvals.values < 0.05))
			#ax[i].plot(
			#	lat_s, lon_s,
			#	'k.', markersize=1, label="Significant"
			#)

			im.colorbar.set_label("1/cm3")
			ax[i].set_title(titles[var]+"\n\n")
			ax[i].set_xlabel('Lat')
			ax[i].add_feature(cfeature.LAND, edgecolor='black')
			ax[i].add_feature(cfeature.COASTLINE)
			ax[i].gridlines(draw_labels=True)
			ax[i].set_extent([-180, 180, -90, 90], ccrs.PlateCarree())
			#ax2.legend()
	plt.suptitle(s)
	plt.subplots_adjust(left=0.05, right=0.95, bottom=0.1, top=0.75, wspace=0.45, hspace=0.0)

	plt.savefig('figures/zonal_means/surface values_'+s+'.png')
