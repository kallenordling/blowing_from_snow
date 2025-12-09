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

var='CCN0.30'
obs_dataset="obs_data/CCNC_SS_0.30.tab"
df = pd.read_csv(obs_dataset, delimiter="\t",skiprows=1)  # Adjust delimiter if necessary
df = df[df['Flag_pollution'] ==0]
# Convert Date/Time to datetime format
df['Date/Time'] = pd.to_datetime(df['Date/Time'])

# Extract date for daily aggregation
df['Date'] = df['Date/Time'].dt.date

# Compute daily mean CP_conc and mean Lat/Lon
daily_means = df.groupby('Date').agg({'CP_conc': 'mean', 'Latitude': 'mean', 'Longitude': 'mean'}).reset_index()
daily_means['Date_str'] = daily_means['Date'].apply(lambda x: x.strftime('%Y%m%d'))
columns = ["Date", "Lat", "Lon", "Lat_tm5", "Lon_tm5", "CP_conc", "tm5_base", "tm5_exp"]
df_output = pd.DataFrame(columns=columns)

data_list=[]
'''
for index, row in daily_means.iterrows():
    date_str = row['Date_str']
    lat = row['Latitude']
    lon = row['Longitude']
    cp_conc = row['CP_conc']
    lat_tm5,lon_tm5,tm5_base,tm5_exp = get_tm5_data(lat,lon,date_str,var)
    print(tm5_exp)
    print(f"Date: {date_str}, Lat: {lat:.2f}, Lon: {lon:.2f}, Lat_tm5:{lat_tm5:.2f},Lon_tm5:{lon_tm5:.2f}, CP_conc: {cp_conc:.2f}, tm5_base: {tm5_base:.2f}, tm5_exp: {tm5_exp:.2f}")
    data_list.append([date_str, lat, lon, lat_tm5, lon_tm5, cp_conc, tm5_base, tm5_exp])

df_output = pd.DataFrame(data_list, columns=columns)
df_output["Date"] = pd.to_datetime(df_output["Date"], format="%Y%m%d")
print(df_output)
df_output.to_csv("tm5_data/tm5_moscai_track.csv")
'''
df_output = pd.read_csv("tm5_data/tm5_moscai_track.csv")
df_output["Date"] = pd.to_datetime(df_output["Date"], format="%Y-%m-%d")
matplotlib.rcParams.update({'font.size': 18})
plt.figure(figsize=(18, 10))

# Plot each variable
plt.plot(df_output["Date"], df_output["CP_conc"], label="CP_conc", color="#0173B2", marker="o",linewidth=5)
plt.plot(df_output["Date"], df_output["tm5_base"], label="tm5_base", color="#DE8F05", linestyle="--", marker="s",linewidth=5)
plt.plot(df_output["Date"], df_output["tm5_exp"], label="tm5_exp", color="#029E73", linestyle=":", marker="d",linewidth=5)

#plot blowing snow events
events=pd.read_csv('blowing_snow_events.csv', parse_dates=["Start_Time", "End_Time"])
for _, row in events.iterrows():
    plt.axvspan(row["Start_Time"], row["End_Time"], color="gray", alpha=0.3)


# Formatting
plt.xlabel("Date")
plt.ylabel("Concentration Values cm-3")
plt.title("CCN 0.3%")
plt.xticks(rotation=45)  # Rotate x-axis labels for better readability
obs_line = mpatches.Patch(color='#0173B2', label="Observations")
tm5_base_line = mpatches.Patch(color='#DE8F05', label="TM5 Base")
tm5_blowing_snow_line = mpatches.Patch(color='#029E73', label="TM5 with Blowing Snow")
blowing_snow_patch = mpatches.Patch(color='gray', alpha=0.3, label="Blowing Snow Event")

# Add custom legend
plt.legend(handles=[obs_line, tm5_base_line, tm5_blowing_snow_line, blowing_snow_patch], loc="upper left")

plt.savefig('figures/mosaic/ccn03.png')
plt.close()
####plot map of the track and TM5
#print(daily_means)# Plot Subdaily Data
#print(df)
fig, axs= plt.subplots(2,2,figsize=(22, 20), subplot_kw={'projection': ccrs.NorthPolarStereo()})
ax=axs[0,0]
ax2=axs[0,1]
ax3=axs[1,0]
ax4=axs[1,1]
ax2 = fig.add_subplot(222, projection=ccrs.Orthographic(0, -90))  # Alternative way to add subplot
ax4 = fig.add_subplot(224, projection=ccrs.Orthographic(0, -90))  # Alternative way to add subplot
ds=xr.open_dataset("/fmi/scratch/project_2001927/nordlin1/TM5/TM5/snow.nc")
print(ds)
ds_fract=(ds['emiss_bs'].mean('time').load()/ds['emiss_ss'].mean('time').load())*100
ds_fract=ds_fract.fillna(0)
ds=ds['emiss_bs'].mean('time').load()#-273.15
area=xr.open_dataset("gridarea.nc")['cell_area']
ds=ds/area/2.64e6
#print max values for oth poles
print(ds.sel(lat=slice(60,90)).max(('lat','lon')),"Arctic max")
print(ds.sel(lat=slice(-90,-60)).max(('lat','lon')),"AnArctic max")
print("fract max")
print(ds_fract.sel(lat=slice(60,90)).max(('lat','lon')),"Arctic max")
print(ds_fract.sel(lat=slice(-90,-60)).max(('lat','lon')),"AnArctic max")
#ax.pcolormesh(ds.lon, ds.lat, ds, cmap="viridis", shading="auto", transform=ccrs.PlateCarree())  # Adjust variable as needed
ds.plot(ax=ax, transform=ccrs.PlateCarree(),vmin=0,vmax=5,add_colorbar=False,cmap="Grays")
im=ds.plot(ax=ax2, transform=ccrs.PlateCarree(),vmin=0,vmax=5,add_colorbar=False,cmap="Grays")

ds_fract.plot(ax=ax3, transform=ccrs.PlateCarree(),vmin=0,vmax=100,add_colorbar=False,cmap="Grays")
im2=ds_fract.plot(ax=ax4, transform=ccrs.PlateCarree(),vmin=0,vmax=100,add_colorbar=False,cmap="Grays")

#ax.set_title("Mosaic Track")

# Add map features
ax.add_feature(cfeature.LAND, edgecolor='black')
ax.add_feature(cfeature.COASTLINE)
ax.gridlines(draw_labels=True)
ax.set_extent([-180, 180, 60, 90], ccrs.PlateCarree())

ax2.add_feature(cfeature.LAND, edgecolor='black')
ax2.add_feature(cfeature.COASTLINE)
ax2.gridlines(draw_labels=True)
ax2.set_extent([-180, 180,-90, -60], ccrs.PlateCarree())

ax3.add_feature(cfeature.LAND, edgecolor='black')
ax3.add_feature(cfeature.COASTLINE)
ax3.gridlines(draw_labels=True)
ax3.set_extent([-180, 180, 60, 90], ccrs.PlateCarree())

ax4.add_feature(cfeature.LAND, edgecolor='black')
ax4.add_feature(cfeature.COASTLINE)
ax4.gridlines(draw_labels=True)
ax4.set_extent([-180, 180,-90, -60], ccrs.PlateCarree())

# Scatter subdaily locations
#ax.scatter(df['Longitude'], df['Latitude'], color='blue', alpha=0.5, label='Subdaily Locations', transform=ccrs.PlateCarree())

# Scatter daily mean locations
ax.scatter(daily_means['Longitude'], daily_means['Latitude'], color='red', alpha=0.5, marker='o', s=100, label='Mosaic location', transform=ccrs.PlateCarree())
ax.scatter(df_output['Lon_tm5'],df_output['Lat_tm5'], color='green', alpha=0.5, marker='o', s=100, label='TM5 Locations', transform=ccrs.PlateCarree())

ax.legend()

cbar_ax = fig.add_axes([0.01, 0.56, 0.97, 0.05])  # Position: [left, bottom, width, height]
fig.colorbar(im, cax=cbar_ax, orientation="horizontal", label="Mean particle flux from blowing snow 1/m2/s")

cbar_ax = fig.add_axes([0.01, 0.07, 0.97, 0.05])  # Position: [left, bottom, width, height]
fig.colorbar(im2, cax=cbar_ax, orientation="horizontal", label="Added particles due to blowing snow (%)")

labels = ['a)', 'b)', 'c)', 'd)']

# Add annotation to upper-left corner of each subplot
for ax, label in zip([ax,ax2,ax3,ax4], labels):
    ax.text(0.02, 0.98, label, transform=ax.transAxes,
            ha='left', va='top', fontsize=20, fontweight='bold')

#plt.tight_layout()
plt.subplots_adjust(left=0.01, right=0.99, bottom=0.2, top=0.95, wspace=0.1, hspace=0.5)
plt.savefig("figures/maps/mosaic_track.png")

print(ds_fract.sel(lat=slice(-92,90)))

