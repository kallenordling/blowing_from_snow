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
norm = mcolors.TwoSlopeNorm(vmin=-5, vcenter=0, vmax=5)
bbox_props = dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", alpha=0.8)
for s in ['winter','summer','annual']:
	fig, ax = plt.subplots(1,3,figsize=(20, 7), subplot_kw={'projection': ccrs.PlateCarree()})
	#(tsr_pert + ttr_pert) - (tsr_ctrl + ttr_ctrl)
	for ind,i in enumerate(['clear','all','cloud']):
		sig=0
		if i == "all":
			exp_ttr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/exp_ttr.nc")['ttr']#.mean('time')
			base_ttr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/base_ttr.nc")['ttr']#.mean('time')
			exp_ttr = select_season(exp_ttr, s)
			base_ttr = select_season(base_ttr, s)
			
			exp_tsr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/exp_tsr.nc")['tsr']#.mean('time')
			base_tsr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/base_tsr.nc")['tsr']#.mean('time')
			exp_tsr = select_season(exp_tsr, s)
			base_tsr = select_season(base_tsr, s)
			F_exp=(exp_tsr+exp_ttr)
			F_base=(base_tsr+base_ttr)
			F=F_exp-F_base
			sig,p_vals=calcsig(F_exp,F_base)
		if i == "clear":
			exp_ttr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/exp_ttrc.nc")['ttrc']#.mean('time')
			base_ttr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/base_ttrc.nc")['ttrc']#.mean('time')
			exp_ttr = select_season(exp_ttr, s)
			base_ttr = select_season(base_ttr, s)
			
			exp_tsr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/exp_tsrc.nc")['tsrc']#.mean('time')
			base_tsr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/base_tsrc.nc")['tsrc']#.mean('time')
			exp_tsr = select_season(exp_tsr, s)
			base_tsr = select_season(base_tsr, s)
			F_exp=(exp_tsr+exp_ttr)
			F_base=(base_tsr+base_ttr)
			F=F_exp-F_base
			sig,p_vals=calcsig(F_exp,F_base)
		if i == "cloud":
			exp_ttr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/exp_ttrc.nc")['ttrc']#.mean('time')
			base_ttr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/base_ttrc.nc")['ttrc']#.mean('time')
			exp_ttr = select_season(exp_ttr, s)
			base_ttr = select_season(base_ttr, s)
			
			exp_tsr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/exp_tsrc.nc")['tsrc']#.mean('time')
			base_tsr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/base_tsrc.nc")['tsrc']#.mean('time')
			exp_tsr = select_season(exp_tsr, s)
			base_tsr = select_season(base_tsr, s)
			F_exp_clear=(exp_tsr+exp_ttr)
			F_base_clear=(base_tsr+base_ttr)
			F_clear=(exp_tsr+exp_ttr)-(base_tsr+base_ttr)

			
			exp_ttr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/exp_ttr.nc")['ttr']#.mean('time')
			base_ttr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/base_ttr.nc")['ttr']#.mean('time')
			exp_ttr = select_season(exp_ttr, s)
			base_ttr = select_season(base_ttr, s)
			
			exp_tsr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/exp_tsr.nc")['tsr']#.mean('time')
			base_tsr=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/ec_data/base_tsr.nc")['tsr']#.mean('time')
			exp_tsr = select_season(exp_tsr, s)
			base_tsr = select_season(base_tsr, s)
			F_all=(exp_tsr+exp_ttr)-(base_tsr+base_ttr)	
			F_exp_all=(exp_tsr+exp_ttr)
			F_base_all=(base_tsr+base_ttr)
			F=F_all-F_clear
			
			F_cloud_exp=(F_exp_all-F_exp_clear)
			F_cloud_base=(F_base_all-F_base_clear)
			sig,p_vals=calcsig(F_cloud_exp,F_cloud_base)
		F=F.mean('time')
		print(sig)
		print(p_vals)
		print("#####SIG######")
		im=F.plot(ax=ax[ind], transform=ccrs.PlateCarree(),vmin=-5,vmax=5,add_colorbar=False,norm=norm,cmap='seismic')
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
		ax[ind].set_title(i+"\n\n\n")

	cbar_ax = fig.add_axes([0.01, 0.07, 0.98, 0.08])  # Position: [left, bottom, width, height]
	fig.colorbar(im, cax=cbar_ax, orientation="horizontal", label="Forcing W/m2")

	#plt.tight_layout()
	plt.subplots_adjust(left=0.01, right=0.99, bottom=0.18, top=0.95, wspace=0.1, hspace=0.0)
	plt.savefig("figures/maps/forcing_"+s+".png")

