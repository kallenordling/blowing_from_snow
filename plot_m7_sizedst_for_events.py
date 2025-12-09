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

base=xr.open_dataset('TM5_base_daily.nc')
exp=xr.open_dataset('TM5_blowingsnow_daily.nc')

events=pd.read_csv('blowing_snow_events.csv', parse_dates=["Start_Time", "End_Time"])
matplotlib.rcParams.update({'font.size': 28})
fig, axes = plt.subplots(nrows=3, ncols=6, figsize=(25, 30))
axes=axes.flatten()
for i,(_, row) in enumerate(events.iterrows()):
	base_event=base.sel(time=slice(row["Start_Time"],row["End_Time"])).mean('time')
	exp_event=exp.sel(time=slice(row["Start_Time"],row["End_Time"])).mean('time')

	axes[i].plot(base_event.diameter,base_event.concentration,'--k',label="base",linewidth=5)
	axes[i].plot(exp_event.diameter,exp_event.concentration,'k',label='with blowing snow',linewidth=5)
	axes[i].set_xlim([1e1, 1e3])
	axes[i].set_xscale('log')
	axes[i].set_title(str(row["Start_Time"].strftime('%Y-%-m-%-d'))+" \n  "+str(row["End_Time"].strftime('%Y-%-m-%-d')))
	if i in [12,13,14,15,16,17]:
		axes[i].set_xlabel('Diameter')
	if i in [0,6,12]:
		axes[i].set_ylabel("DN/logDp")
axes[0].legend()
plt.savefig('figures/mosaic/event_particles.png')

