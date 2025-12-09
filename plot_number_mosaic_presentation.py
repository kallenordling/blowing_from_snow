import numpy as np 
#import pingouin as pg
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
import sys
import numpy as np
from scipy import stats

def williams_test(r12, r13, r23, n):
    """The Williams test (Evan J. Williams. 1959. Regression Analysis, volume 14. Wiley, New York, USA)
    
    A test of whether the population correlation r12 equals the population correlation r13.
    Significant: p < 0.05
    
    Arguments:
        r12 (float): correlation between x1, x2
        r13 (float): correlation between x1, x3
        r23 (float): correlation between x2, x3
        n (int): size of the population
        
    Returns:
        t (float): Williams test result
        p (float): p-value of t-dist
    """
    if r12 < r13:
        print('r12 should be larger than r13')
        sys.exit()
    elif n <= 3:
        print('n should be larger than 3')
        sys.exit()
    else:
        K = 1 - r12**2 - r13**2 - r23**2 + 2*r12*r13*r23
        denominator = np.sqrt(2*K*(n-1)/(n-3) + (((r12+r13)**2)/4)*((1-r23)**3))
        numerator = (r12-r13) * np.sqrt((n-1)*(1+r23))
        t = numerator / denominator
        p = 1 - stats.t.cdf(t, df=n-3) # changed to n-3 on 30/11/14
        return t, p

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

	return lat,lon, base_num,exp_num


obs_dataset="obs_data/cpc3025_pollution_flag_1min.tab"
df = pd.read_csv(obs_dataset, delimiter="\t",skiprows=43)  # Adjust delimiter if necessary
df = df[df['Flag'] ==0]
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
    lat_tm5,lon_tm5,tm5_base,tm5_exp = get_tm5_data(lat,lon,date_str)
    print(tm5_exp)
    print(f"Date: {date_str}, Lat: {lat:.2f}, Lon: {lon:.2f}, Lat_tm5:{lat_tm5:.2f},Lon_tm5:{lon_tm5:.2f}, CP_conc: {cp_conc:.2f}, tm5_base: {tm5_base:.2f}, tm5_exp: {tm5_exp:.2f}")
    data_list.append([date_str, lat, lon, lat_tm5, lon_tm5, cp_conc, tm5_base, tm5_exp])

df_output = pd.DataFrame(data_list, columns=columns)
df_output["Date"] = pd.to_datetime(df_output["Date"], format="%Y%m%d")
print(df_output)
df_output.to_csv("tm5_data/tm5_moscai_track_number.csv")
'''
df_output = pd.read_csv("tm5_data/tm5_moscai_track_number.csv")
df_output["Date"] = pd.to_datetime(df_output["Date"], format="%Y-%m-%d")
matplotlib.rcParams.update({'font.size': 18})

fig, ax = plt.subplots(figsize=(18, 10))
ax1=ax.twinx()
# Plot each variable
#ax.plot(df_output["Date"], df_output["CP_conc"], label="CP_conc", color="#0173B2", marker="o",linewidth=5)
ax.plot(df_output["Date"], df_output["tm5_base"], label="tm5_base", color="#DE8F05", linestyle="--", marker="s",linewidth=5)
ax.plot(df_output["Date"], df_output["tm5_exp"], label="tm5_exp", color="#029E73", linestyle=":", marker="d",linewidth=5)

ratio= ((df_output["tm5_exp"]-df_output["tm5_base"])/df_output["tm5_base"])*100
#ax1.plot(df_output["Date"], ratio, label="Added particles", color="black", linestyle=":", marker="d",linewidth=5)
#plot blowing snow events
events=pd.read_csv('blowing_snow_events.csv', parse_dates=["Start_Time", "End_Time"])
for _, row in events.iterrows():
    plt.axvspan(row["Start_Time"], row["End_Time"], color="gray", alpha=0.3)


# Formatting
plt.xlabel("Date")
ax1.set_ylabel("Added particles (%)")
ax.set_ylabel("Concentration Values cm-3 (model)")
plt.title("Particle number consentration%")
plt.xticks(rotation=45)  # Rotate x-axis labels for better readability

obs_line = mpatches.Patch(color='#0173B2', label="Observations")
tm5_base_line = mpatches.Patch(color='#DE8F05', label="TM5 Base")
tm5_blowing_snow_line = mpatches.Patch(color='#029E73', label="TM5 with Blowing Snow")

blowing_snow_patch = mpatches.Patch(color='gray', alpha=0.3, label="Blowing Snow Event")
ratio = mpatches.Patch(color='black', label="Added particles (%)")
# Add custom legend
plt.legend(handles=[obs_line, tm5_base_line, tm5_blowing_snow_line, blowing_snow_patch,ratio], loc="upper left")

plt.savefig('figures/mosaic/number_2.png')
plt.close()
corr_base = df_output['CP_conc'].corr(df_output['tm5_base'])
corr_exp = df_output['CP_conc'].corr(df_output['tm5_exp'])

print("Correlation with tm5_base:", corr_base)
print("Correlation with tm5_exp:", corr_exp)

df_clean = df_output[['CP_conc', 'tm5_base', 'tm5_exp']].dropna()

# Get the three pairwise correlations
r1 = df_clean['CP_conc'].corr(df_clean['tm5_base'])   # correlation 1
r2 = df_clean['CP_conc'].corr(df_clean['tm5_exp'])    # correlation 2
r3 = df_clean['tm5_base'].corr(df_clean['tm5_exp'])   # correlation between the two model outputs

n = len(df_clean)  # sample size

# Perform Steiger's Z-test for dependent correlations
res = williams_test(r2, r1,r3,n)

print(res)
