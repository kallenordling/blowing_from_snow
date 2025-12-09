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
import seaborn as sns
import matplotlib.lines as mlines

def select_month(data, month_name):
	month_mapping = {
		"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4,
		"May": 5, "Jun": 6, "Jul": 7, "Aug": 8,
		"Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12
	}

	# Convert month name to corresponding number
	month_number = month_mapping.get(month_name)
	if month_number is None:
		raise ValueError(f"Invalid month name: {month_name}. Use full month names (e.g., 'January').")
    
	# Select data for the given month
	return data.sel(time=data['time'].dt.month == month_number)

base=xr.open_dataset('TM5_base_daily.nc').load()
exp=xr.open_dataset('TM5_blowingsnow_daily.nc').load()

months=['Nov','Dec','Jan','Feb','Mar','Apr']
model2=pd.read_csv('other_paper_data/model.csv')
obs=pd.read_csv('other_paper_data/measurment.csv')

print(model2)
matplotlib.rcParams.update({'font.size': 28})
fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(25, 30))
axes=axes.flatten()
print(exp)

labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)', '(g)', '(h)', '(i)', '(j)']

for i,m in enumerate(months):
	base_event=select_month(base,m).median('time')
	exp_event=select_month(exp,m).median('time')
	#print(exp_event)
	#othermodel
	with_bs=model2[['Diameter',m+"_withBS"]]	
	no_bs=model2[['Diameter',m+"_noBS"]]
	obs_=obs[['Diameter',m+"_median",m+"_up",m+"_down"]]	
	#print(with_bs)
	ax2=axes[i].twinx()
	ax2.plot(base_event.diameter,base_event.concentration,'--k',label="base",linewidth=5)
	ax2.plot(exp_event.diameter,exp_event.concentration,'k',label='with blowing snow',linewidth=5)
		
	axes[i].plot(with_bs['Diameter'],with_bs[m+"_withBS"],'b',linewidth=5)
	axes[i].plot(no_bs['Diameter'],no_bs[m+"_noBS"],'--b',linewidth=5)

	axes[i].errorbar(obs['Diameter'],obs[m+"_median"],yerr=[obs[m+"_down"],obs[m+"_up"]],linewidth=1,color='g')
	axes[i].set_xlim([1e1, 1e3])
	axes[i].set_xscale('log')
	axes[i].set_title(m)
	axes[i].text(0.1, 1.07, labels[i], transform=axes[i].transAxes,
			ha='right', va='top', fontsize=35, fontweight='bold')
	if m in ['Apr','Feb','Dec']:
		ax2.set_ylabel("DN/logDp (TM5)")
	if m in ['Nov','Jan','Mar']:
		axes[i].set_ylabel("DN/logDp (obs and GEOS-Chem-TOMAS)")
	if m in ['Mar','Apr']:
		
		axes[i].set_xlabel('Diameter (nm)')

# Define custom lines
tm5_bs = mlines.Line2D([], [], color='black', linestyle='-', label="TM5 with blowing snow",linewidth=5)
tm5_no_bs = mlines.Line2D([], [], color='black', linestyle='--', label="TM5 noBS",linewidth=5)
geos_bs = mlines.Line2D([], [], color='blue', linestyle='-', label="GEOS with BS",linewidth=5)
geos_no_bs = mlines.Line2D([], [], color='blue', linestyle='--', label="GEOS without BS",linewidth=5)
observations = mlines.Line2D([], [], color='green', linestyle='-', label="Observations",linewidth=5)
axes[0].legend(handles=[tm5_bs, tm5_no_bs, geos_bs, geos_no_bs, observations], loc='upper center', bbox_to_anchor=(0.55, 1.4), ncol=2, frameon=False)

plt.savefig('figures/mosaic/particles_numbers_monthly.png')

