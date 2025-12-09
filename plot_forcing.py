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

def calcmean(ds):
	if 'latitude' in ds.coords:
		ds = ds.rename({'latitude':'lat'})
	if 'longitude' in ds.coords:
		ds = ds.rename({'longitude':'lon'})
	weights = np.cos(np.deg2rad(ds.lat))	
	ds_weighted = ds.weighted(weights)
	return ds_weighted.mean(("lon", "lat")).values


fig, ax = plt.subplots(1,1,figsize=(20, 10), subplot_kw={'projection': ccrs.PlateCarree()})
#(tsr_pert + ttr_pert) - (tsr_ctrl + ttr_ctrl)
exp=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/exp_ifs.nc")#.mean('time')
base=xr.open_dataset("/fmi/projappl/project_2001927/nordlin1/papers/blowing_from_snow/base_ifs.nc")#.mean('time')
F=(exp['tsr']+exp['ttr'])-(base['tsr']+base['ttr'])
F=F.mean('time')
print(F)

im=F.plot(ax=ax, transform=ccrs.PlateCarree(),vmin=-5,vmax=5)

#ax.set_title("Mosaic Track")

# Add map features
ax.add_feature(cfeature.LAND, edgecolor='black')
ax.add_feature(cfeature.COASTLINE)
ax.gridlines(draw_labels=True)
ax.set_extent([-180, 180, -90, 90], ccrs.PlateCarree())


cbar_ax = fig.add_axes([0.01, 0.07, 0.98, 0.08])  # Position: [left, bottom, width, height]
fig.colorbar(im, cax=cbar_ax, orientation="horizontal", label="Forcing W/m2")

#plt.tight_layout()
plt.subplots_adjust(left=0.01, right=0.99, bottom=0.18, top=0.95, wspace=0.1, hspace=0.0)

# Add a small white rectangle in the bottom right corner
bbox_props = dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="black", alpha=0.8)

# You might need to tweak these coords based on your map
mean=calcmean(F)
ax.text(
    0.99, 0.038,
    f"{mean:.2f} W/m²",
    transform=ax.transAxes,
    fontsize=14,
    verticalalignment='top',
    horizontalalignment='right',
    bbox=bbox_props)


plt.savefig("figures/maps/forcing.png")

