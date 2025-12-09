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


var='CCN0.30'
obs_dataset="obs_data/CCNC_SS_0.30.tab"
df = pd.read_csv(obs_dataset, delimiter="\t",skiprows=1)  # Adjust delimiter if necessary

# Convert Date/Time to datetime format
df['Date/Time'] = pd.to_datetime(df['Date/Time'])

# Extract date for daily aggregation
df['Date'] = df['Date/Time'].dt.date

# Compute daily mean CP_conc and mean Lat/Lon
daily_means = df.groupby('Date').agg({'CP_conc': 'mean', 'Latitude': 'mean', 'Longitude': 'mean'}).reset_index()
daily_means['Date_str'] = daily_means['Date'].apply(lambda x: x.strftime('%Y%m%d'))
columns = ["Date", "Lat", "Lon", "Lat_tm5", "Lon_tm5", "CP_conc", "tm5_base", "tm5_exp"]

df_output = pd.read_csv("tm5_data/tm5_moscai_track_number.csv")
df_output["Date"] = pd.to_datetime(df_output["Date"], format="%Y-%m-%d")
matplotlib.rcParams.update({'font.size': 18})


# Plot each variable

#plot blowing snow events
dfs=[]
events=pd.read_csv('blowing_snow_events.csv', parse_dates=["Start_Time", "End_Time"])
for _, row in events.iterrows():
	event =  df_output[(df_output['Date'] >= row["Start_Time"]) & (df_output['Date'] <= row["End_Time"])]
	dfs.append(event)
merge_df=pd.concat(dfs).reset_index(drop=True)
print(merge_df)

selected_columns = merge_df[['CP_conc', 'tm5_base', 'tm5_exp']]
selected_columns = selected_columns.rename(columns={'CP_conc': 'Observations', 'tm5_base': 'TM5 Base','tm5_exp': 'TM5 with Blowing Snow'})
# Formatting
sns.set_palette("colorblind")
plt.figure(figsize=(18, 10))
plt.ylabel("Concentration Values cm-3")
plt.title("Particle consentration during blowing snow event")
plt.xticks(rotation=45)  # Rotate x-axis labels for better readability
sns.boxplot(data=selected_columns)
plt.savefig('figures/mosaic/number_events.png')
plt.close()


