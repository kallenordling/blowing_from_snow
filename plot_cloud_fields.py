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
norm = mcolors.TwoSlopeNorm(vmin=-0.2, vcenter=0, vmax=0.2)
bbox_props = dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", alpha=0.8)
# Create 10 colors for negative, white for 0, and 10 colors for positive
neg_colors = plt.cm.RdBu_r(np.linspace(0.0, 0.5, 10))
pos_colors = plt.cm.RdBu_r(np.linspace(0.5, 1.0, 10))
colors = np.vstack([neg_colors, [1, 1, 1, 1], pos_colors])  # white in middle

# Custom colormap
cmap = ListedColormap(colors)

# Set levels from -0.2 to 0.2 with 21 bins
levels = np.linspace(-0.2, 0.2, 21 + 1)  # 22 boundaries for 21 bins

# Discrete norm
norm = BoundaryNorm(levels, ncolors=cmap.N, clip=True)
for s in ['winter','summer','annual']:
	fig, ax = plt.subplots(1,3,figsize=(20, 7), subplot_kw={'projection': ccrs.PlateCarree()})
	#(tsr_pert + ttr_pert) - (tsr_ctrl + ttr_ctrl)
	for ind,i in enumerate(['mcc','lcc','hcc']):
		exp=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/exp_"+i+".nc")[i]#.mean('time')
		base=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/base_"+i+".nc")[i]#.mean('time')
		exp = select_season(exp, s)
		base = select_season(base, s)


		print(exp)
		print(base)
		F=exp-base
		F=F.mean('time')
		print(F)


		# FDR correction (Benjamini-Hochberg)


		sig,p_val=calcsig(exp,base)
		print(sig.shape)
		im=F.plot(ax=ax[ind], transform=ccrs.PlateCarree(),add_colorbar=False,cmap=cmap, norm=norm)
		ax[ind].contourf(F.lon,F.lat,sig, levels=[0.5, 1], colors='none', hatches=['....'], linewidths=0,transform=ccrs.PlateCarree())
		mean=calcmean(F)
		ax[ind].text(
		    0.99, 0.038,
		    f"{mean:.2f}",
		    transform=ax[ind].transAxes,
		    fontsize=14,
		    verticalalignment='top',
		    horizontalalignment='right',
		    bbox=bbox_props)
		    
	#ax.set_title("Mosaic Track")

		# Add map features
		ax[ind].add_feature(cfeature.LAND, edgecolor='black')
		ax[ind].add_feature(cfeature.COASTLINE)
		ax[ind].gridlines(draw_labels=True)
		ax[ind].set_extent([-180, 180, -90, 90], ccrs.PlateCarree())
		ax[ind].set_title(i+'\n\n\n')

	cbar_ax = fig.add_axes([0.01, 0.07, 0.98, 0.08])  # Position: [left, bottom, width, height]
	fig.colorbar(im, cax=cbar_ax, orientation="horizontal", label="Change in cloud cover")

	#plt.tight_layout()
	plt.suptitle(s)
	plt.subplots_adjust(left=0.01, right=0.99, bottom=0.18, top=0.95, wspace=0.1, hspace=0.0)
	plt.savefig("figures/maps/clouds_"+s+".png")

