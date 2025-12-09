import pygrib
import pandas as pd
import xarray as xr
import glob
from pathlib import Path


years=['02','03','04','05','06','07','08','09','10','11','12']
years=['02','03','04','05','06','07','08','09','10','11','12','13','14','15','16','17','18','19','20','21']
var_list_={'mcc':0,'lcc':0,'hcc':0,'tsr':0,'tsrc':0,'ttr':0,'ttrc':0}
#var_list_={'tsr':0,'tsrc':0,'ttr':0,'ttrc':0}
var_list_={'strc':0,'ssrc':0,'ssr':0,'str':0,'yclw':0,}
var_list_={'tclw':0}
var_list_short=['strc','ssrc','ssr','str']
for v_name,_ in var_list_.items():
	var_list={v_name:0}
	for y in years:
		filename = Path(f'base_{y}_{v_name}.nc')
		if filename.exists():
    			print(f"{filename} exists.")
    			#continue
		dss=[]
		file_pattern='/fmi/scratch/project_2001927/nordlin1/ECEARTH-RUNS/e002/output/ifs/0'+y+'/ICMGGe002+*'
		print(file_pattern)
		files = sorted(glob.glob(file_pattern))

		# Loop through files
		try:
			for f in files:
				print(f)
				grbs = pygrib.open(f)
				for grb in grbs:
					if grb.shortName in var_list_short:
		    				print(grb.name,grb.shortName,grb.parameterName)
				input('wait')
				dss_m=[]

				tmp = grbs.select(shortName=v_name)
				#tsr_ = grbs.select(shortName="tsr")#[0]
				#ttr_ = grbs.select(shortName="ttr")#[0]
				print(tmp)
				for out in tmp:
					#tmp = list(out)
					#out_vars={}
					#for v in tmp:
					#	out_vars[v_name] = (["lat", "lon"],v.values)
					#print(out[0].values)

					print(out)
					print(out.day,out.hour)
					#input()
					#data=tsr.values
					lats,lons = out.latlons()
					#print(data.shape,lats.shape,lons.shape)
					#input('wait')
					#print(lats)
					timestamp = pd.to_datetime(f"{out.year}-{out.month:02d}-{out.day:02d} {out.hour:02d}:00:00")
					print(timestamp)
					ds = xr.Dataset(
					    {v_name:(["lat", "lon"],out.values)},
					    coords={
						"lat": (["lat"], lats[:, 0]),
						"lon": (["lon"], lons[0, :]),
						"time": timestamp,  # Add time
					    },
					)#.to_dask_dataframe()
					dss_m.append(ds)
				tmp=xr.concat(dss_m,dim='time')
				dss.append(tmp)
			#print(dss)
			final_ds =xr.concat(dss,dim='time').resample(time='1D').sum()
			if v_name in ['tsr','tsrc','ttr','ttrc','strc','ssrc','ssr','str']:
				final_ds[v_name]=final_ds[v_name]/(24*60*60)
			final_ds=final_ds.resample(time='1M').mean()
			print(final_ds)
			#input('wait')
			final_ds.to_netcdf('base_'+y+'_'+v_name+'.nc')
		except:
			print("error")

	#ds=xr.open_dataset('base_'+y+'.nc').resample(time='1D').sum()
	#ds=ds/(24*60*60)
	#print(ds)
	#ds.to_netcdf("base_unit_corr_"+y+".nc")
