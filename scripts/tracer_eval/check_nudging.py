"""Compare the winds and temperature of a restart with ERA5: check_nudging.py <year_dir> <ISO time of the restart>."""
import sys,torch,numpy as np,datetime as dt
from types import SimpleNamespace as NS
import xarray as xr,warnings; warnings.filterwarnings('ignore')
from aoba import era5_nudging as E
from aoba.thermodynamics import diagnose_pressure_temperature
run,when=sys.argv[1],dt.datetime.fromisoformat(sys.argv[2])
d=torch.load(run+'/restart.pt',map_location='cpu',weights_only=False); a=vars(d['atmos'])
m=xr.open_zarr(run+'/../mesh.zarr',consolidated=False); r=lambda x: torch.tensor(np.radians(x.values),dtype=torch.float64)
mesh=NS(lat_cell=r(m.lat_cell),lon_cell=r(m.lon_cell),area_cell=torch.tensor(m.area_cell.values))
st=E.init_nudging(mesh,'/mnt/ssd/era5_arco_1p5')
_,_,T=diagnose_pressure_temperature(a['rho_d'],a['theta_m'],a['q_v'])
uv=a['u_xyz'].float(); u=(uv*st.e_east[:,None]).sum(0); v=(uv*st.e_north[:,None]).sum(0)
i,w=st.mirror.time_index(E.hours_since_epoch(when)); s=E._snapshot(st,i) ; s2=E._snapshot(st,i+1)
z=(1-w)*s['z']+w*s2['z']; zc=a['z_c'].float()
Tr=E._vertical_interp(z,(1-w)*s['t']+w*s2['t'],zc,lapse=0.0065); W=E._vertical_interp(z,(1-w)*s['uvw']+w*s2['uvw'],zc); ur=(W*st.e_east[:,None]).sum(0)
A=mesh.area_cell/mesh.area_cell.sum(); rms=lambda x:float(((x.double()**2)*A).sum().sqrt())
print('ncut',st.filt.n_max,'time',when)
print('   z_km  T: bias rms rms_large | u: rms rms_large sd_ref')
for k in range(0,64,4):
    if zc[k].mean()>26000: break
    dT=T[k]-Tr[k]; du=u[k]-ur[k]
    print(f'{zc[k].mean()/1e3:7.2f}  {float((dT*A).sum()):6.2f} {rms(dT):5.2f} {rms(st.filt(dT[None])[0]):5.2f} | {rms(du):6.2f} {rms(st.filt(du[None])[0]):5.2f} {rms(ur[k]):6.2f}')
