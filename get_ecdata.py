import pygrib
import pandas as pd
import xarray as xr
import glob
import numpy as np
# List of years
years = ['02','03','04','05','06','07','08','09','10','11','12','13','14','15','16','17','18','19','20','21']
# Variables to extract
var_list = ['mcc', 'lcc', 'hcc', 'tsr', 'tsrc', 'ttr', 'ttrc']
var_list=['tclw','tciw','tcw','tcwv']
path="/fmi/scratch/project_2001927/nordlin1/ECEARTH-RUNS/"
# Loop through each variable
for v_name in var_list:
    print(f"Processing variable: {v_name}")
    yearly_datasets = []

    # Loop through each year
    for y in years:
        file_pattern = f'/mnt/puhti/ECEARTH-RUNS/e002/output/ifs/0{y}/ICMGGe002+*'
        files = sorted(glob.glob(file_pattern))
        print(f"Found {len(files)} files for year 20{y}")

        all_datasets = []

        for f in files:
            try:
                grbs = pygrib.open(f)
                grbs.seek(0)
                #for grb in grbs:
                #    print(grb)
                #input('waikt')
                selected = grbs.select(shortName=v_name)

                datasets = []
                for grb in selected:
                    lats, lons = grb.latlons()
                    timestamp = pd.to_datetime(f"{grb.year}-{grb.month:02d}-{grb.day:02d} {grb.hour:02d}:00:00")
                    values = grb.values.astype(np.float32)
                    ds = xr.Dataset(
                        {v_name: (["lat", "lon"], values)},
                        coords={
                            "lat": (["lat"], lats[:, 0]),
                            "lon": (["lon"], lons[0, :]),
                            "time": timestamp,
                        },
                    )
                    datasets.append(ds)
                if datasets:
                    all_datasets.append(xr.concat(datasets, dim="time"))

            except Exception as e:
                print(f"Error processing file {f}: {e}")
                continue

        if all_datasets:
            yearly_ds = xr.concat(all_datasets, dim="time")
            yearly_datasets.append(yearly_ds)

    if yearly_datasets:
        full_ds = xr.concat(yearly_datasets, dim="time")
        daily_ds = full_ds.resample(time="1D").sum()

        # Normalize if it's energy flux variable
        if v_name in ['tsr', 'tsrc', 'ttr', 'ttrc']:
            daily_ds[v_name] = daily_ds[v_name] / (24 * 60 * 60)  # Convert from J/m2 to W/m2

        output_filename = 'base_'+y+'_'+v_name+'.nc'
        daily_ds.to_netcdf(output_filename, engine="netcdf4", compute=True)
        print(f"Saved: {output_filename}")
        
        
for v_name in var_list:
    print(f"Processing variable: {v_name}")
    yearly_datasets = []

    # Loop through each year
    for y in years:
        file_pattern = f'//mnt/puhti/ECEARTH-RUNS/e001/output/ifs/0{y}/ICMGGe002+*'
        files = sorted(glob.glob(file_pattern))
        print(f"Found {len(files)} files for year 20{y}")

        all_datasets = []

        for f in files:
            try:
                grbs = pygrib.open(f)
                selected = grbs.select(shortName=v_name)

                datasets = []
                for grb in selected:
                    lats, lons = grb.latlons()
                    timestamp = pd.to_datetime(f"{grb.year}-{grb.month:02d}-{grb.day:02d} {grb.hour:02d}:00:00")
                    values = grb.values.astype(np.float32)
                    ds = xr.Dataset(
                        {v_name: (["lat", "lon"], values)},
                        coords={
                            "lat": (["lat"], lats[:, 0]),
                            "lon": (["lon"], lons[0, :]),
                            "time": timestamp,
                        },
                    )
                    datasets.append(ds)
                if datasets:
                    all_datasets.append(xr.concat(datasets, dim="time"))

            except Exception as e:
                print(f"Error processing file {f}: {e}")
                continue

        if all_datasets:
            yearly_ds = xr.concat(all_datasets, dim="time")
            yearly_datasets.append(yearly_ds)

    if yearly_datasets:
        full_ds = xr.concat(yearly_datasets, dim="time")
        daily_ds = full_ds.resample(time="1D").sum()

        # Normalize if it's energy flux variable
        if v_name in ['tsr', 'tsrc', 'ttr', 'ttrc']:
            daily_ds[v_name] = daily_ds[v_name] / (24 * 60 * 60)  # Convert from J/m2 to W/m2

        output_filename = 'exp_'+y+'_'+v_name+'.nc'
        daily_ds.to_netcdf(output_filename, engine="netcdf4", compute=True)
        print(f"Saved: {output_filename}")        
