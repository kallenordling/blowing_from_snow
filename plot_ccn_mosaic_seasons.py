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

def select_season(data, season):
    """
    Select a specific season from an xarray Dataset or DataArray.
    
    Parameters:
    data : xarray.Dataset or xarray.DataArray
        Input data with a 'time' coordinate.
    season : str
        One of 'DJF', 'MAM', 'JJA', 'SON' (case-insensitive).
    
    Returns:
    xarray.Dataset or DataArray containing only the selected season.
    """
    season = season.upper()
    if season not in ['DJF', 'MAM', 'JJA', 'SON']:
        raise ValueError("Season must be one of 'DJF', 'MAM', 'JJA', 'SON'")
    
    return data.where(data['time'].dt.season == season, drop=True)

def get_closest_point_data(dataset, lat, lon):
	'''
	print(dataset['lat'])
	print(dataset['lon'])
	print(lat,lon)
	input('wait')
	lat_diff = np.abs(dataset['lat'].values - lat)
	lon_diff = np.abs((dataset['lon'].values) - (lon))
        
	lat_idx = lat_diff.argmin().item()
	lon_idx = lon_diff.argmin().item()
	'''
	closest_data = dataset.sel(lat=lat, lon=lon,method='nearest')#.values
	tm5_lat=closest_data['lat'].values
	tm5_lon=closest_data['lon'].values
	#print(closest_data)
	#input('wait')
	return closest_data.values,tm5_lat,tm5_lon


def get_tm5_data(lat,lon,date,var):
        df = pd.DataFrame(columns=['EXP','MONTH','value'])

        print(date)
        baseline=xr.open_mfdataset("/fmi/scratch/project_2001927/nordlin1/TM5/TM5/test/rundir/output/general_TM5_general_output_"+date+"*_daily.nc")[var].mean('time').sel(lev=1).load()
        exp=xr.open_mfdataset("/fmi/scratch/project_2001927/nordlin1/TM5/TM5/test2/rundir/output/general_TM5_general_output_"+date+"*_daily.nc")[var].mean('time').sel(lev=1).load()
        
        baseline,lat,lon=get_closest_point_data(baseline, lat, lon)
        exp,lat,lon=get_closest_point_data(exp, lat, lon)
	

        return lat,lon, baseline,exp


####plot map of the track and TM5
#print(daily_means)# Plot Subdaily Data
#print(df)

plt.rcParams.update({'font.size': 24})
fig, ax= plt.subplots(2,4,figsize=(22, 20), subplot_kw={'projection': ccrs.NorthPolarStereo()})

ds_org=xr.open_dataset("/fmi/scratch/project_2001927/nordlin1/TM5/TM5/snow.nc")
for ii,s in enumerate(['DJF','MAM','JJA','SON']):
	print(s)
	ds=select_season(ds_org,s)
	print(ds)
	
	ds_fract=(ds['emiss_bs'].mean('time').load()/ds['emiss_ss'].mean('time').load())*100
	ds_fract=ds_fract.fillna(0)
	ds=ds['emiss_bs'].mean('time').load()#-273.15


	area=xr.open_dataset("gridarea.nc")['cell_area']
	ds=ds/area/2.64e6


	#print max values for oth poles
	print(s)
	print(ds.sel(lat=slice(60,90)).max(('lat','lon')),"Arctic max")
	#print(ds.sel(lat=slice(-90,-60)).max(('lat','lon')),"AnArctic max")
	print("fract max")
	print(ds_fract.sel(lat=slice(60,90)).max(('lat','lon')),"Arctic max")
	
	print("########")
	#print(ds_fract.sel(lat=slice(-90,-60)).max(('lat','lon')),"AnArctic max")

	#ax.pcolormesh(ds.lon, ds.lat, ds, cmap="viridis", shading="auto", transform=ccrs.PlateCarree())  # Adjust variable as needed
	im=ds.plot(ax=ax[0,ii], transform=ccrs.PlateCarree(),vmin=0,vmax=5,add_colorbar=False,cmap="Grays",levels=21)
	im2=ds_fract.plot(ax=ax[1,ii], transform=ccrs.PlateCarree(),vmin=0,vmax=100,add_colorbar=False,cmap="Grays",levels=21)

	#ax.set_title("Mosaic Track")

	# Add map features
	ax[0,ii].add_feature(cfeature.LAND, edgecolor='black')
	ax[0,ii].add_feature(cfeature.COASTLINE)
	#ax[0,ii].gridlines(draw_labels=True)
	ax[0,ii].set_extent([-180, 180, 60, 90], ccrs.PlateCarree())
	ax[0,ii].set_title(s+"\n\n")

	ax[1,ii].add_feature(cfeature.LAND, edgecolor='black')
	ax[1,ii].add_feature(cfeature.COASTLINE)
	#ax[1,ii].gridlines(draw_labels=True)
	ax[1,ii].set_extent([-180, 180, 60, 90], ccrs.PlateCarree())



cbar_ax = fig.add_axes([0.01, 0.56, 0.97, 0.05])  # Position: [left, bottom, width, height]
fig.colorbar(im, cax=cbar_ax, orientation="horizontal", label="Mean particle flux from blowing snow 1/m2/s")

cbar_ax = fig.add_axes([0.01, 0.09, 0.97, 0.05])  # Position: [left, bottom, width, height]
fig.colorbar(im2, cax=cbar_ax, orientation="horizontal", label="Added particles due to blowing snow (%)")
'''
labels = ['a)', 'b)', 'c)', 'd)']

# Add annotation to upper-left corner of each subplot
for ax, label in zip([ax,ax2,ax3,ax4], labels):
    ax.text(0.02, 0.98, label, transform=ax.transAxes,
            ha='left', va='top', fontsize=20, fontweight='bold')
'''
#plt.tight_layout()
plt.subplots_adjust(left=0.01, right=0.99, bottom=0.2, top=0.95, wspace=0.1, hspace=0.5)
plt.savefig("figures/maps/mosaic_track_artic_seasons.png")
plt.close()

fig, ax= plt.subplots(2,4,figsize=(22, 20), subplot_kw={'projection': ccrs.SouthPolarStereo()})

ds_org=xr.open_dataset("/fmi/scratch/project_2001927/nordlin1/TM5/TM5/snow.nc")
for ii,s in enumerate(['DJF','MAM','JJA','SON']):
	print(s)
	ds=select_season(ds_org,s)
	print(ds)
	
	ds_fract=(ds['emiss_bs'].mean('time').load()/ds['emiss_ss'].mean('time').load())*100
	ds_fract=ds_fract.fillna(0)
	ds=ds['emiss_bs'].mean('time').load()#-273.15


	area=xr.open_dataset("gridarea.nc")['cell_area']
	ds=ds/area/2.64e6


	#print max values for oth poles
	print(s)

	print(ds.sel(lat=slice(-90,-60)).max(('lat','lon')),"AnArctic max")
	print("fract max")
	print(ds_fract.sel(lat=slice(-90,-60)).max(('lat','lon')),"AnArctic max")
	print("#######")
	#ax.pcolormesh(ds.lon, ds.lat, ds, cmap="viridis", shading="auto", transform=ccrs.PlateCarree())  # Adjust variable as needed
	im=ds.plot(ax=ax[0,ii], transform=ccrs.PlateCarree(),vmin=0,vmax=5,add_colorbar=False,cmap="Grays",levels=20)
	im2=ds_fract.plot(ax=ax[1,ii], transform=ccrs.PlateCarree(),vmin=0,vmax=100,add_colorbar=False,cmap="Grays",levels=20)

	#ax.set_title("Mosaic Track")

	# Add map features
	ax[0,ii].add_feature(cfeature.LAND, edgecolor='black')
	ax[0,ii].add_feature(cfeature.COASTLINE)
	ax[0,ii].gridlines(draw_labels=True)
	#ax[0,ii].set_extent([-180, 180, -60, -90], ccrs.PlateCarree())
	ax[0,ii].set_title(s+"\n")

	ax[1,ii].add_feature(cfeature.LAND, edgecolor='black')
	ax[1,ii].add_feature(cfeature.COASTLINE)
	#ax[1,ii].gridlines(draw_labels=True)
	ax[1,ii].set_extent([-180, 180, -60, -90], ccrs.PlateCarree())



cbar_ax = fig.add_axes([0.01, 0.56, 0.97, 0.05])  # Position: [left, bottom, width, height]
fig.colorbar(im, cax=cbar_ax, orientation="horizontal", label="Mean particle flux from blowing snow 1/m2/s")

cbar_ax = fig.add_axes([0.01, 0.07, 0.97, 0.05])  # Position: [left, bottom, width, height]
fig.colorbar(im2, cax=cbar_ax, orientation="horizontal", label="Added particles due to blowing snow (%)")
'''
labels = ['a)', 'b)', 'c)', 'd)']

# Add annotation to upper-left corner of each subplot
for ax, label in zip([ax,ax2,ax3,ax4], labels):
    ax.text(0.02, 0.98, label, transform=ax.transAxes,
            ha='left', va='top', fontsize=20, fontweight='bold')
'''
#plt.tight_layout()
plt.subplots_adjust(left=0.01, right=0.99, bottom=0.2, top=0.95, wspace=0.1, hspace=0.5)
plt.savefig("figures/maps/mosaic_track_anartic_seasons.png")


print(ds_fract.sel(lat=slice(-92,90)))

