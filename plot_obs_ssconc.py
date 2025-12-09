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
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import seaborn as sns
import pandas as pd
from sklearn.neighbors import KernelDensity
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches
import glob
import os
import regionmask
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import json
from matplotlib.patches import Rectangle
import matplotlib.patches as patches

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
def plot_box(mean_base,mean_exp,std_base,std_exp,month,ax):
	width=0.3
	colors=sns.color_palette("tab10", 4)
	means=[mean_base,mean_exp]
	stds=[std_base,std_exp]
	for i,(mean,std) in enumerate(zip(means,stds)):
		#print(i)
		#input('wait')
		#values=df[df['type'] == t]
		#print(values)

		height=2*std

		print(height)
		#print(x)
		addition=0
		#label_="Hot periods"

		#	label_="Cold"
		color_=0
		if i==0:
			addition-=width/2
			color_="#DE8F05"
		if i==1:
			addition+=width/2
			color_="#029E73"
		#addition=0
		#print(label)
		rect = patches.Rectangle(
				((month - width / 2)+addition, mean-std),  # Bottom left corner (x, y)
				width,                  # Width of the box
				height,                 # Height of the box
				edgecolor='black',      # Border color
				facecolor=color_,  # Fill color
				#label=label_,         # Label for the legend
				linewidth=3
				)

		ax.plot([(month - width / 2)+addition,(month - width / 2)+addition+width],[mean,mean],linewidth=3,color='k')

		#low=x.loc[0.025]
		#high=x.loc[0.975]
		#if low <0:
		#	low=0
		#ax.plot([gwl+addition,gwl+addition],[x.loc[0.25],low],linewidth=3,color='k')
		#ax.plot([gwl+addition,gwl+addition],[x.loc[0.75],high],linewidth=3,color='k')
    # Add the rectangle to the plot
		ax.add_patch(rect)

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

def get_tm5_data(lat,lon,station):
    df = pd.DataFrame(columns=['EXP','MONTH','value','std'])
    print(df)
    for date in ['01','02','03','04','05','06','07','08','09','10','11','12']:
        print(date)
        baseline=xr.open_mfdataset("/fmi/scratch/project_2001927/nordlin1/TM5/TM5/test/rundir/output/general_TM5_general_output_2020"+date+"*_daily.nc")['sconcss']#.mean('time').load()
        exp=xr.open_mfdataset("/fmi/scratch/project_2001927/nordlin1/TM5/TM5/test2/rundir/output/general_TM5_general_output_2020"+date+"*_daily.nc")['sconcss']#.mean('time').load()
        #print(baseline)
        #print('#####')
        #print(exp)        
        baseline,lat,lon=get_closest_point_data(baseline, lat, lon)
        #baseline2,lat,lon=get_closest_point_data(baseline2, lat, lon)

        print(lat.data,lon.data)
        exp,lat,lon=get_closest_point_data(exp, lat, lon)

        print(lat.data,lon.data)

        data={'EXP':'base','MONTH':date,'value':np.mean(baseline),'std':np.std(baseline)}
        df_base=pd.DataFrame(data,index=[0])
        df=pd.concat([df,df_base], ignore_index=True)


        data={'EXP':'blowing_snow','MONTH':date,'value':np.mean(exp),'std':np.std(baseline)}
        df_base=pd.DataFrame(data,index=[0])
        df=pd.concat([df,df_base], ignore_index=True)

        print(df)
        input('wait')
    df.to_csv('data_'+station+'.csv')
    return lat,lon

stats1 = {'Neumayer':[-70.66,-8.26],
         'Halley':[-75.60,-26.21],
         'Concordi':[-75.09,123.33],
          'Dumont':[-66.67,140],
          'Palmer':[-64.77,-64.05], 
          'Irafoss':[64.08,-21.01],
          'Bredkalen':[63.85,15.33],
          'Karasjok':[69.46,25.21],
          'Pallas':[68.00,24.23],
          'Zeppelin':[79,12],
          'Villum':[81.60,-16.67],
          'Alert':[82.49,-62.34],
          'Summit':[72.58,-38.48]}
labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)', '(g)', '(h)']   
obs_set={'Villum':'villum_2020.csv','Zeppelin':'zeppelin_2020.csv','Alert':'alert_2020.csv'}
matplotlib.rcParams.update({'font.size': 28})
fig, ax = plt.subplots(1, 3, figsize=(25, 15),sharex=True,sharey=True)

for index,(station,file) in enumerate(obs_set.items()):
    lat = stats1[station][0]
    lon = stats1[station][1]
    print(lat, lon)
    #lat_model,lon_model = get_tm5_data(lat, lon,station)
    #print(lat_model,lon_model)
    lat_model,lon_model=81.0, -16.5
    obs_df = pd.read_csv('obs_data/'+file, delimiter="\t")
    model_df=pd.read_csv('data_'+station+'.csv',index_col=0)
    model_df[model_df['value'] > 1]=np.nan
    model_df['value']=model_df['value']*1e9
    model_df['std']=model_df['std']*1e9
    obs_df['Start time'] = pd.to_datetime(obs_df['Start time'])
    monthly_means = obs_df.groupby(obs_df['Start time'].dt.to_period("M"))['Value'].mean()
    #obs_df['day_of_year'] = obs_df['start_date'].dt.dayofyear

    monthly_means = monthly_means.reset_index()
    monthly_means.columns = ['Month', 'Mean Value']
    monthly_means['Month'] = monthly_means['Month'].dt.month


    base_t=(model_df[model_df['EXP'] == 'base'].groupby('MONTH')['value'].mean())
    base_t_err=(model_df[model_df['EXP'] == 'base'].groupby('MONTH')['std'].mean())
    exp_t=(model_df[model_df['EXP'] == 'blowing_snow'].groupby('MONTH')['value'].mean())
    exp_t_err=(model_df[model_df['EXP'] == 'blowing_snow'].groupby('MONTH')['std'].mean())



    data={'EXP':['obs']*len(monthly_means),'MONTH':monthly_means['Month'].tolist(),'value':monthly_means['Mean Value'].tolist()}#,'day_of_year':obs_df['day_of_year'].tolist()}
    df_obs=pd.DataFrame(data)
    df = pd.concat([df_obs,base_t,exp_t], ignore_index=True)
    print(base_t[1])
    print(exp_t[1])
    print("base ERRO")
    print(base_t_err)
    print("EXP ERR")
    print(exp_t_err)
    
    for i in range(1,13):
    	print(i)
    	plot_box(base_t[i],exp_t[i],base_t_err[i],exp_t_err[i],i,ax[index])
    #input('wait')
    obs_t= (df[df['EXP'] == 'obs'])['value']#.groupby('MONTH')['value'].mean())
    #base_t=(df[df['EXP'] == 'base'])['value']#.groupby('MONTH')['value'].mean())
    #exp_t=(df[df['EXP'] == 'blowing_snow'])['value']#.groupby('MONTH')['value'].mean())
    print(obs_t,'obs_t')
    print(base_t,'base_t')
    print(base_t_err)
    #plt.figure()
    ax[index].plot(range(1,13),obs_t,linewidth=5,color='#0173B2', label="Observations")
    #ax[index].errorbar(range(1,13),base_t,yerr=base_t_err,label="TM5 Base",linewidth=5,color='#DE8F05')
    #ax[index].errorbar(range(1,13),exp_t,yerr=exp_t_err,label='TM5 with Blowing Snow',linewidth=5,color='#029E73')
    ax[index].set_xticks(ticks=range(1, 13))
    ax[index].set_xlabel("Month")
    ax[index].set_ylabel("µg/m³")
    ax[index].grid(True)
    ax[index].text(0.1, 1.05, labels[index], transform=ax[index].transAxes,
			ha='right', va='top', fontsize=35, fontweight='bold')
    ax[index].set_title(station)
legend_elements = [
    Line2D([0], [0], color='#0173B2', lw=6, label='Observations'),  # Line
    Patch(facecolor='#DE8F05', edgecolor='black', label='TM5 Baseline'),  # Box
    Patch(facecolor='#029E73', edgecolor='black', label='TM5 with Blowing Snow')  # Box
]
ax[index].legend(handles=legend_elements)
plt.savefig('figures/stations/stations_monmean.png')
plt.close()

