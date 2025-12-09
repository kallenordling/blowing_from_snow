import numpy as np 

from scipy.special import erf

import matplotlib.pyplot as plt 

#import netCDF4 as nc 
#from mpl_toolkits.basemap import Basemap
import xarray as xr
import matplotlib as mpl

from matplotlib.colors import LogNorm
import pandas as pd
import datetime
import os
#from xclim import ensembles
import glob
import matplotlib
import seaborn as sns
import matplotlib.patches as mpatches

def get_closest_point_data(dataset, lat, lon):
	closest_data = dataset.sel(lat=lat, lon=lon,method='nearest')#.values
	tm5_lat=closest_data['lat'].values
	tm5_lon=closest_data['lon'].values
	#print(closest_data)
	#input('wait')
	return closest_data.values,tm5_lat,tm5_lon

def day_of_year(row):
	# Get the first day of the given week, month, and year
	first_day_of_month = datetime.datetime(2021, row['MONTH'], 1)
	first_day_of_week = first_day_of_month + datetime.timedelta(weeks=row['week']-1)
    
	# Adjust the date to the first day of that week
	first_day_of_week = first_day_of_week - datetime.timedelta(days=first_day_of_week.weekday())
    
	# Calculate the day of the year
	return first_day_of_week.timetuple().tm_yday


def get_tm5_data(lat,lon,date):
	df = pd.DataFrame(columns=['EXP','MONTH','value'])

	print(date)
	base=xr.open_mfdataset("/fmi/scratch/project_2001927/nordlin1/TM5/TM5/test/rundir/output/general_TM5_general_output_"+date+"*_daily.nc")#[var].mean('time').sel(lev=1).load()
	exp_=xr.open_mfdataset("/fmi/scratch/project_2001927/nordlin1/TM5/TM5/test2/rundir/output/general_TM5_general_output_"+date+"*_daily.nc")
	base_num=0
	exp_num=0
	for v in ['N_ACI','N_ACS','N_AII','N_AIS','N_COI','N_COS','N_NUS']:
		baseline=base[v].mean('time').sel(lev=1).load()
		exp=exp_[v].mean('time').sel(lev=1).load()
		baseline,lat,lon=get_closest_point_data(baseline, lat, lon)
		exp,lat,lon=get_closest_point_data(exp, lat, lon)
		exp_num+=exp*1e-6
		base_num+=baseline*1e-6

	return base_num,exp_num


obs_dataset="obs_data/neumayer_2020_particle_number.csv"
df = pd.read_csv(obs_dataset, delimiter="\t",na_filter=True)  # Adjust delimiter if necessary
df.fillna(0,inplace=True)
df = df[df['NumFlag'] ==0]
# Convert Date/Time to datetime format
df['Date/Time'] = pd.to_datetime(df['Start_time'])

# Extract date for daily aggregation
df['Date'] = df['Date/Time'].dt.date

# Compute daily mean CP_conc and mean Lat/Lon
daily_means = df.groupby('Date').agg({'Value': 'mean'}).reset_index()
daily_means['Date_str'] = daily_means['Date'].apply(lambda x: x.strftime('%Y%m%d'))

columns = ["Date", "Value", "tm5_base", "tm5_exp"]
df_output = pd.DataFrame(columns=columns)

data_list=[]
lat,lon=-70.66,-8.26

for index, row in daily_means.iterrows():
    date_str = row['Date_str']


    cp_conc = row['Value']
    tm5_base,tm5_exp = get_tm5_data(lat,lon,date_str)
    print(tm5_exp)
    print(f"Date: {date_str}, CP_conc: {cp_conc:.2f}, tm5_base: {tm5_base:.2f}, tm5_exp: {tm5_exp:.2f}")
    data_list.append([date_str, cp_conc, tm5_base, tm5_exp])

df_output = pd.DataFrame(data_list, columns=columns)
df_output["Date"] = pd.to_datetime(df_output["Date"], format="%Y%m%d")
print(df_output)
df_output.to_csv("tm5_data/tm5_neumayer_number.csv")

df_output = pd.read_csv("tm5_data/tm5_neumayer_number.csv")
df_output["Date"] = pd.to_datetime(df_output["Date"], format="%Y-%m-%d")
matplotlib.rcParams.update({'font.size': 18})

fig, ax = plt.subplots(figsize=(18, 10))
ax1=ax.twinx()
# Plot each variable
ax1.plot(df_output["Date"], df_output["Value"], label="obs", color="blue", marker="o",linewidth=5)
ax.plot(df_output["Date"], df_output["tm5_base"], label="tm5_base", color="red", linestyle="--", marker="s",linewidth=5)
ax.plot(df_output["Date"], df_output["tm5_exp"], label="tm5_exp", color="green", linestyle=":", marker="d",linewidth=5)


# Formatting
plt.xlabel("Date")
ax1.set_ylabel("Concentration Values cm-3 (OBS)")
ax.set_ylabel("Concentration Values cm-3 (model)")
plt.title("Particle number consentration%")
plt.xticks(rotation=45)  # Rotate x-axis labels for better readability
obs_line = mpatches.Patch(color='blue', label="Observations")
tm5_base_line = mpatches.Patch(color='red', label="TM5 Base")
tm5_blowing_snow_line = mpatches.Patch(color='green', label="TM5 with Blowing Snow")
blowing_snow_patch = mpatches.Patch(color='gray', alpha=0.3, label="Blowing Snow Event")

# Add custom legend
plt.legend(handles=[obs_line, tm5_base_line, tm5_blowing_snow_line, blowing_snow_patch], loc="upper left")

plt.savefig('figures/stations/neumayer_2020.png')
plt.close()



