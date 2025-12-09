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
import glob
class plot_m7():

	'''

	Class for plotting M7 data.

	'''

	def __init__(self):

		pass



def modal_fraction(R,limit,sigma=1.59):

	# calculate fraction of lognormal 

	# mode (input: CMR: R, modewidth: sigma) 

	# below a given radius (limit)

	hr=0.5*np.sqrt(2.0)

	z=(np.log(limit)-np.log(R))/np.log(sigma)

	frac=0.5+0.5*erf(z*hr)

	return frac



def read_SD(infile):

	# read sizedistribution data number concentrations (N_*)

	# and radii (RWET_*) of M7 modes from infile

	# returns RW_out and N_out

	N=[]

	RW=[]

	#indataset=xr.open_dataset(infile)

	for var in infile.variables:

		if 'RWET_' in var:

			#print var

			RW.append(var)

		if 'N_' in var:

			#print var

			N.append(var)
	'''
	ss=np.shape(RW[0])

	RW_out=np.zeros((len(RW),ss[0],ss[1],ss[2],ss[3]))

	N_out=np.zeros((len(N),ss[0],ss[1],ss[2],ss[3]))

	for i in range(len(RW)):

		RW_out[i,:,:,:,:]=RW[i]

	for i in range(len(N)):

		N_out[i,:,:,:,:]=N[i]
	'''
	return RW,N

def read_var(infile,var):

	#data=[]

	attr=[]

	indataset=xr.open_dataset(infile)

	dims=indataset.variables[var].dimensions[:]

	#for dim in dims:

	#	print len(indataset.dimensions[dim])

	#data=np.zeros(dims)

	#print np.shape(data)

	for i in indataset.variables[var].ncattrs():

		attr.append(indataset.variables[var].getncattr(i))

	#for var in indataset.variables:

	data=indataset.variables[var][:]

	#print np.shape(data),type(data)

	return data,attr

def discretize_mode(R,N):

	lnr=np.linspace(-50,10,600)

	#print max(len(N)),max(len(lnr))

	#print (np.shape(N)),(np.shape(lnr))

	pn=np.zeros((np.max(np.shape(N)),np.max(np.shape(lnr))))

	for i in range(len(N[:])):

		#print lnr-np.log(R[0,i])

		pn[i,:]=(N[i]/(np.sqrt(2*np.pi)*np.log(1.59)))*np.exp(-((lnr-np.log(R[i]))**2)/(2*(np.log(1.59))**2))

	data=pn

	return data,lnr

def discretize_m7(R,N):

	lnr=np.linspace(-50,10,600)

	#print max(len(N)),max(len(lnr))

	#print (np.shape(N)),(np.shape(lnr))

	pns=np.zeros((np.max(np.shape(N)),np.max(np.shape(lnr))))

	pks=np.zeros((np.max(np.shape(N)),np.max(np.shape(lnr))))

	pas=np.zeros((np.max(np.shape(N)),np.max(np.shape(lnr))))

	pcs=np.zeros((np.max(np.shape(N)),np.max(np.shape(lnr))))

	pki=np.zeros((np.max(np.shape(N)),np.max(np.shape(lnr))))

	pai=np.zeros((np.max(np.shape(N)),np.max(np.shape(lnr))))

	pci=np.zeros((np.max(np.shape(N)),np.max(np.shape(lnr))))

	#print np.shape(pns)

	for i in range(len(N[0,:])):

		#print lnr-np.log(R[0,i])

		pns[i,:]=(N[0,i]/(np.sqrt(2*np.pi)*np.log(1.59)))*np.exp(-((lnr-np.log(R[0,i]))**2)/(2*(np.log(1.59))**2))

		pks[i,:]=(N[1,i]/(np.sqrt(2*np.pi)*np.log(1.59)))*np.exp(-((lnr-np.log(R[1,i]))**2)/(2*(np.log(1.59))**2))

		pas[i,:]=(N[2,i]/(np.sqrt(2*np.pi)*np.log(1.59)))*np.exp(-((lnr-np.log(R[2,i]))**2)/(2*(np.log(1.59))**2))

		pcs[i,:]=(N[3,i]/(np.sqrt(2*np.pi)*np.log(2.00)))*np.exp(-((lnr-np.log(R[3,i]))**2)/(2*(np.log(2.00))**2))

		pki[i,:]=(N[4,i]/(np.sqrt(2*np.pi)*np.log(1.59)))*np.exp(-((lnr-np.log(R[4,i]))**2)/(2*(np.log(1.59))**2))

		pai[i,:]=(N[5,i]/(np.sqrt(2*np.pi)*np.log(1.59)))*np.exp(-((lnr-np.log(R[5,i]))**2)/(2*(np.log(1.59))**2))

		pci[i,:]=(N[6,i]/(np.sqrt(2*np.pi)*np.log(2.00)))*np.exp(-((lnr-np.log(R[6,i]))**2)/(2*(np.log(2.00))**2))

	data_s=pns+pks+pas+pcs;

	data_i=pki+pai+pci;

	return data_i,data_s,lnr

def plot_mean_m7(a,data_i,data_s,lnr,color='b',name=None,single=False,ylims=[1e1, 1e3]):



	#plt.figure()

	if single:

		a.loglog(2*np.exp(lnr),np.mean(data_s[:,:]+data_i[:,:],0)*1e-6,color=color,ls='-',lw=3,label=name)

		

	else:

		a.loglog(2*np.exp(lnr),np.mean(data_s[:,:],0)*1e-6,color=color,ls='-',lw=3,label=name)

		a.loglog(2*np.exp(lnr),np.mean(data_i[:,:],0)*1e-6,color=color,ls='--',lw=3,label=name)

	a.set_xlabel('Dp [m]')

	a.set_ylabel('Concentration [cm-3]')

	a.set_xlim([1e-9, 1e-5])

	a.set_ylim(ylims)

def add_week_number(df):
    df['timestamp'] = pd.to_datetime(df['end_date'])
    df['week_number'] = df['timestamp'].dt.isocalendar().week
    df['day_of_year'] = df['timestamp'].dt.dayofyear
    return df

def day_of_year(row):
	# Get the first day of the given week, month, and year
	first_day_of_month = datetime.datetime(2021, row['MONTH'], 1)
	first_day_of_week = first_day_of_month + datetime.timedelta(weeks=row['week']-1)
    
	# Adjust the date to the first day of that week
	first_day_of_week = first_day_of_week - datetime.timedelta(days=first_day_of_week.weekday())
    
	# Calculate the day of the year
	return first_day_of_week.timetuple().tm_yday

def save_data(time,r,data,name):
    print(time.shape)
    print(data.shape)
    print(r)
    #time = xr.DataArray(time, dims="time", name="time")

    ds = xr.Dataset(
    {
        "concentration": (["time", "diameter"], data.T)
    },
    coords={
        "time": time,
        "diameter": r
    }
    )
    ds.to_netcdf(name+".nc")
def plot_sd_pcolor(data_base,data_exp,lnr,times):
	matplotlib.rcParams.update({'font.size': 18})
	f,a=plt.subplots(1,3,figsize=[20,10])

	#print np.shape(range(len(N[0,:]))) 

	#print np.shape(data_s) 

	#print np.shape(lnr) 

	time=np.linspace(0,12,12)

	ss=np.shape(data_base)

	time=np.linspace(0,ss[0],ss[0]+1)

	#print time

	x,y=np.meshgrid(times,2*np.exp(lnr))
	y=y*1e9
	#im=plt.pcolor( time,2*np.exp(lnr),np.transpose(data[:,:])*1e-6,norm=LogNorm(vmin=0.1, vmax=1000))
	print(x.shape,y.shape,data_base.shape)
	save_data(times,y[:,0],np.transpose(data_base[:,:]*1e-6),"TM5_base_daily")
	save_data(times,y[:,0],np.transpose(data_exp[:,:]*1e-6),"TM5_blowingsnow_daily")
	#im=plt.pcolormesh( x[:,0:364],y[:,0:364],np.transpose(data[:,:])*1e-6,norm=LogNorm(vmin=0.1, vmax=1000))
	im=a[0].pcolormesh( x[:,0:365],y[:,0:365],np.transpose(data_base[:,:])*1e-6,norm=LogNorm(vmin=0.1, vmax=1000))
	cb=plt.colorbar(im)
	im.set_clim([1e-1 ,1e3])
	im=a[1].pcolormesh( x[:,0:365],y[:,0:365],np.transpose(data_exp[:,:])*1e-6,norm=LogNorm(vmin=0.1, vmax=1000))
	cb=plt.colorbar(im)
	im.set_clim([1e-1 ,1e3])
	im=a[2].pcolormesh( x[:,0:365],y[:,0:365],np.transpose(data_exp[:,:]-data_base[:,:])*1e-6,vmin=-10,vmax=10,cmap="RdBu")
	cb=plt.colorbar(im)
	#im=a.pcolor( np.transpose(data_s[:,:])*1e-6)
	for i in range(0,3):
		a[i].set_yscale('log')

		a[i].set_ylim([1e1, 1e3])

		a[i].set_yscale('log')
	a[0].set_title('BASE')
	a[1].set_title('With blowing from snow')
	a[2].set_title('Difference EXP-BASE')
	for ax in a:
		plt.sca(ax)  # Aseta nykyinen akseli
		plt.xticks(rotation=45) 
	'''
	station="Villum"
	model_df=pd.read_csv('data_'+station+'.csv',index_col=0)
	model_df[model_df['value'] > 1]=np.nan
	model_df['value']=model_df['value']*1e9

	d = "2021-W26"
	r = datetime.datetime.strptime(d + '-1', "%Y-W%W-%w")
	exp_df=model_df.loc[model_df['EXP'] == 'blowing_snow']
	exp_df['day_of_year'] = exp_df.apply(day_of_year, axis=1)
	exp_df=exp_df.sort_values(by=['day_of_year'])
	print(exp_df)
	obs_df = pd.read_csv('obs_data/Villum_na_2000-2023.csv')
	obs_df = obs_df[obs_df['year'] == 2021]
	obs_df=add_week_number(obs_df)
	print(obs_df)
	cb=plt.colorbar(im)
	twin1 = a[0].twinx()
	#print np.max(data)
	print(len(exp_df['value'].tolist()))
	#twin1.plot(exp_df.sort_values(by="day_of_year")['day_of_year'].tolist(),exp_df['value'].tolist(),label="model")
	#twin1.plot(obs_df.sort_values(by="day_of_year")['day_of_year'].tolist(),obs_df['meas'].tolist(),label="obs")
	
	twin1 = a[0].twinx()
	twin2 = a[1].twinx()
	twin3 = a[2].twinx()
	df = pd.read_csv('results.csv',parse_dates=['start_date'], index_col=['start_date'])
	print(df)
	print(df['meas'].resample('M').mean())
	df1=df['model_bs'].resample('M').mean()
	df2=df['model_base'].resample('M').mean()
	df3=df['meas'].resample('M').mean()
	df=pd.concat([df1,df2,df3],axis=1)
	print(df.index,'df')
	#print(pd.to_datetime(['start_date'],errors='coerce'))
	#df['start_date'] = pd.to_datetime(['start_date'],errors='coerce')
	#df = df.set_index('start_date')
	#print(df.index)
	
	twin1.plot(df.index, df['meas'], label='Means', marker='o')
	twin1.plot(df.index, df['model_bs'], label='Model Blowing snow', marker='s')
	twin1.plot(df.index, df['model_base'], label='Model Based', marker='^')
	
	twin2.plot(df.index, df['meas'], label='Means', marker='o')
	twin2.plot(df.index, df['model_bs'], label='Model Blowing snow', marker='s')
	twin2.plot(df.index, df['model_base'], label='Model Based', marker='^')
	
	twin3.plot(df.index, df['meas'], label='Means', marker='o')
	twin3.plot(df.index, df['model_bs'], label='Model Blowing snow', marker='s')
	twin3.plot(df.index, df['model_base'], label='Model Based', marker='^')
	twin3.legend()
	'''
	plt.savefig('size_dist_daily.png')

	#fdddf

def plot_N_map(N,lon,lat,normalize=False,cbarlabel='N [m-3]',bounds=np.array([-2.0,-1.6,-1.2,-0.8,-0.6,-0.4,-0.2,-0.1,0.0,0.1,0.2,0.4,0.6,0.8,1.2,1.6,2.0]),cmap=plt.cm.RdBu_r,fig=None,ax1=None):

	if np.shape(N)!=(90,120):

		exit()

	#print ax1,fig

	if ax1==None or fig==None:

		fig,ax1=plt.subplots(1,figsize=(10,6))

	#cmap=plt.cm.RdBu_r

	m = Basemap(projection='robin',lon_0=0,ax=ax1)

	

	m.drawcoastlines()

	nlats = len(lat)

	nlons = len(lon)

	lons, lats = np.meshgrid(lon, lat)

	if normalize:

		#bounds = [-0.375,-0.3,-0.225,-0.15,-0.075,-0.025,0.025,0.075,0.15,0.225,0.30,0.375]

		norm = mpl.colors.BoundaryNorm(bounds, 11)

		if cmap==None:

			cmap=plt.get_cmap('Greens',11) 

		#bounds = np.array([-2.0,-1.6,-1.2,-0.8,-0.6,-0.4,-0.2,-0.1,0.0,0.1,0.2,0.4,0.6,0.8,1.2,1.6,2.0])

		norm = mpl.colors.BoundaryNorm(bounds, cmap.N)



		cs = m.pcolormesh(lons,lats,(N.squeeze()),norm=norm,latlon=True,cmap=cmap)

	else:

		cs = m.pcolormesh(lons,lats,(N.squeeze()),latlon=True,cmap=cmap)



	m.drawparallels(np.arange(-90.,120.,30.))

	m.drawmeridians(np.arange(0.,360.,60.))

	#m.drawmapboundary(fill_color='aqua')

	#plt.title("Robinson Projection")

	

	plt.colorbar(cs,orientation='horizontal',ax=ax1,label=cbarlabel)

	return fig,ax1

def zonal(data,lat,lev=None,ax=None,bounds=[0,25,50,75,100,250,500,750,1000,2500,5000,7500]):

	if ax==None:

		f,ax=plt.subplots(1)

	# mean over time and lon

	if lev==None:

		lev=np.linspace(1,34,34)

	mycmap=plt.get_cmap('Greens',len(bounds))

	normi=mpl.colors.BoundaryNorm(bounds,ncolors=mycmap.N)

	#print data.mean(axis=(0,3)).transpose().shape,lev.shape,lat.shape

	x,y=np.meshgrid(lat,lev)

	cs=ax.pcolormesh(x,y,data.mean(axis=(0,3))*1e-6,norm=normi,cmap=mycmap)

	cbarlabel='N'

	plt.colorbar(cs, orientation='horizontal',label=cbarlabel)

	ax.set_xticklabels(lat)

	return ax
	
	def get_closest_point_data(dataset, lat, lon):
	    lat_diff = np.abs(dataset['lat'] - lat)
	    lon_diff = np.abs((dataset['lon']+180) - (lon+180))
		
	    lat_idx = lat_diff.argmin().item()
	    lon_idx = lon_diff.argmin().item()

	    closest_data = dataset.sel(lat=dataset['lat'][lat_idx], lon=dataset['lon'][lon_idx])
	    return closest_data,dataset['lat'][lat_idx],dataset['lon'][lon_idx]

def get_closest_point_data(dataset, lat, lon,time):
    pos_data=pd.read_csv('position.csv',parse_dates=['time'])
    print(pos_data)
    print(time)
    data=pos_data.loc[pos_data['time'] == time]
    print(data,len(data))
    if len(data) == 0:
       return 0,0,0
    #input('wait')
    lat = np.mean(data['Latitude'].values)
    lon = np.mean(data['Longitude'].values)
    print(lat,lon)
    lat_diff = np.abs(dataset['lat'] - lat)
    lon_diff = np.abs((dataset['lon']+180) - (lon+180))
        
    lat_idx = lat_diff.argmin().item()
    lon_idx = lon_diff.argmin().item()

    closest_data = dataset.sel(lat=dataset['lat'][lat_idx], lon=dataset['lon'][lon_idx])
    return  closest_data,dataset['lat'][lat_idx],dataset['lon'][lon_idx]
    
def get_tm5_data(lat,lon):
    #df = pd.DataFrame(columns=['EXP','MONTH','value'])
    #print(df)
    base_lst_RW=[]
    exp_lst_RW=[]
    exp_lst_N=[]
    base_lst_N=[]
    m=['01','02','03','04','05','06','07','08','09','10','11','12']
    times=[]
    path="/fmi/scratch/project_2001927/nordlin1/TM5/TM5/"
    for y in ['2019','2020']:
        for date in ['01','02','03','04','05','06','07','08','09','10','11','12']:
            print(date)
            file_pattern = os.path.join(path+"test/rundir/output/", "general_TM5_general_output_"+y+date+"*_daily.nc")
            nc_files = glob.glob(file_pattern)
            nc_files_base = sorted(nc_files, key=lambda x: x.split('.'))#[2])
            #print(nc_files_base)
            file_pattern = os.path.join(path+"test2/rundir/output/", "general_TM5_general_output_"+y+date+"*_daily.nc")
            nc_files = glob.glob(file_pattern)
            nc_files_exp = sorted(nc_files, key=lambda x: x.split('.'))
            #print(file_pattern)
            for f_base,f_exp in zip(nc_files_base,nc_files_exp):
                timestamp=f_base.split('_')[5]
                timestamp=pd.to_datetime(timestamp, format='%Y%m%d', errors='coerce')

    
                baseline=xr.open_dataset(f_base)
                exp=xr.open_dataset(f_exp)
                baseline_vars_RW,baseline_vars_N=read_SD(baseline)
                exp_vars_RW,exp_vars_N= read_SD(exp)
                print(baseline_vars_RW)
                baseline_RW=baseline[baseline_vars_RW]
                exp_RW=exp[exp_vars_RW]
                baseline_N=baseline[baseline_vars_N]
                exp_N=exp[exp_vars_N]
                print(baseline)
                print('#####')
                print(exp)        
                baseline_N,lat,lon=get_closest_point_data(baseline_N, lat, lon,timestamp)
                print(lat)
                if lat==0:
                  continue
       	        times.append(timestamp)
                baseline_RW,lat,lon=get_closest_point_data(baseline_RW, lat, lon,timestamp)
                #baseline2,lat,lon=get_closest_point_data(baseline2, lat, lon)
                base_lst_N.append(baseline_N.load())
                base_lst_RW.append(baseline_RW.load())
                print(lat.data,lon.data)
                exp_RW,lat,lon=get_closest_point_data(exp_RW, lat, lon,timestamp)
                exp_N,lat,lon=get_closest_point_data(exp_N, lat, lon,timestamp)
                exp_lst_N.append(exp_N.load())
                exp_lst_RW.append(exp_RW.load())
    
    exp_xr_RW=xr.concat(exp_lst_RW, dim="time")#.groupby('time.month').median()
    base_xr_RW=xr.concat(base_lst_RW, dim="time")#.groupby('time.month').median()
    print(exp_xr_RW)

    print('write exp N')
    exp_xr_RW.to_netcdf("SD_exp_RW.nc")
    print('write baselin N')
    base_xr_RW.to_netcdf("SD_base_RW.nc")
    
    
    exp_xr_N=xr.concat(exp_lst_N, dim="time")#.groupby('time.month').median()
    base_xr_N=xr.concat(base_lst_N, dim="time")#.groupby('time.month').median()
    print(exp_xr_N)
    print('write exp RW')
    exp_xr_N.to_netcdf("SD_exp_N.nc")
    print('write baselin RW')
    base_xr_N.to_netcdf("SD_base_N.nc")
    
    return lat,lon,times

def main():

	#NNUS,NUS_attr=read_var('../output/20_28.hourly.nc','N_NUS')

	#read_var('../output/20_28.hourly.nc','N_NUS')

	lat=81.60
	lon=-16.67
	#lat,lon,times=get_tm5_data(lat,lon)
	#R,N=read_SD('../output/20_28.hourly.nc')

	#time=xr.open_dataset("SD_base_RW.nc").gro.mean().month.to_numpy()
	N=xr.open_dataset("SD_base_N.nc")#.resample(time="M").mean()
	print(N)
	times=N.time
	print(times.shape)
	print(N)
	#input('wait')
	N=N.sel(lev=1).to_array().to_numpy()
	R=xr.open_dataset("SD_base_RW.nc").sel(lev=1).to_array().to_numpy()#.resample(time="M").mean().sel(lev=1).to_array().to_numpy()
	N_exp=xr.open_dataset("SD_exp_N.nc").sel(lev=1).to_array().to_numpy()#.resample(time="M").mean().sel(lev=1).to_array().to_numpy()
	R_exp=xr.open_dataset("SD_exp_RW.nc").sel(lev=1).to_array().to_numpy()#.resample(time="M").mean().sel(lev=1).to_array().to_numpy()

	data_i,data_s,lnr=discretize_m7(R,N)
	data_i_exp,data_s_exp,lnr=discretize_m7(R_exp,N_exp)
	plot_sd_pcolor(data_s,data_s_exp,lnr,times)
	#plt.pcolormesh(time,R,N*1e-6,norm=LogNorm(vmin=0.1, vmax=1000))
	#plt.yscale('log')
	#plt.show()
	#readdataset=nc.Dataset('../output/20_28.hourly.nc')

	#lon=readdataset.variables['longitude'][:]

	#lat=readdataset.variables['latitude'][:]

	#value=24.0

	#lonidx = (np.abs(lon-value)).argmin()

	#value=61.0

	#latidx = (np.abs(lat-value)).argmin()

	'''

	gbdataset=nc.Dataset('../griddef_62.nc','r')

	gb=gbdataset.variables['area'][:]



	AOD_NEWSOA,NUS_attr=read_var('../SOA.2010.mm.nc','od550aer')

	AOD_AP3,NUS_attr=read_var('../AP3-CTRL2016.od550aer.mm.nc','od550aer')



	print np.shape(AOD_NEWSOA)

	print np.shape(AOD_AP3)

	print 'AP3',np.mean(np.mean(AOD_AP3,0)),0.098#*gb)/np.sum(gb)

	print 'NEWSOA',np.mean(np.mean(AOD_NEWSOA,0)),0.105#*gb)/np.sum(gb)


	
	#AOD,NUS_attr=read_var('SOA.2010.mm.nc','od550aer')-

	plt.figure()

	bounds=np.array([0.0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.2])

	plot_N_map(np.squeeze(np.mean(AOD_NEWSOA[:,:,:],0)),lon,lat,True,'AOD [1]',bounds,plt.cm.Greens)

	plt.figure()

	bounds=np.array([0.0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.2])

	plot_N_map(np.squeeze(np.mean(AOD_AP3[:,:,:],0)),lon,lat,True,'AOD [1]',bounds,plt.cm.Greens)

	plt.figure()

	bounds=np.array([-0.225,-0.175,-0.125,-0.075,-0.05,-0.025,-0.01,0.01,0.025,0.05,0.075,0.125,0.175,0.225])

	plot_N_map(np.squeeze(np.mean(AOD_NEWSOA[:,:,:]-AOD_AP3[:,:,:],0)),lon,lat,True,'AOD [1]',bounds)

	'''

	#plt.figure()

	R_hyde=np.squeeze(R)

	N_hyde=np.squeeze(N)

	#plot_N_map(np.squeeze(np.mean(np.sum(N[:,:,0,:,:]*1e-6,0),0)),lon,lat,False,'N [cm-3]')

#	plt.figure()

	R=None

	N=None

	#plot_m7(R_hyde,N_hyde)

	#plt.figure()

	#plt.loglog(np.mean(R_hyde[:,:],1),np.mean(N_hyde[:,:],1),'r',lw=2)



	#plt.show()

if __name__ == "__main__":

	main()
