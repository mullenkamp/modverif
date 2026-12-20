# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2", "netCDF4>=1.6", "pyproj>=3.6"]
# ///
"""
Reference cells for ``modverif.match.nearest_cells`` from MET Point-Stat's ``NEAREST`` interpolation, frozen into
``met_nearest.json``.

MET (the Model Evaluation Tools, Apache-2.0, https://github.com/dtcenter/MET) is not on PyPI. Create its environment
once (about 2.5 GB; metplus 6.2.1 ships MET 12.2.2), then run this script with the environment's path:

    mamba create -y -p <met_env> -c conda-forge metplus=6.2.1
    uv run modverif/tests/reference/make_met_nearest_reference.py <met_env>

``test_match.test_nearest_cells_matches_met`` reads only the JSON, so it never skips and does not depend on MET
installing (``docs/development.md``, "Adding a verification method"). Rerun this script only to regenerate or recheck
the values. A changed file is a changed reference and goes in the changelog.

Each grid's values are its cells' ids (``iy * nx + ix``), so MET's forecast value at a point names the cell it chose,
and a point missing from MET's matched pairs is one MET put off the grid. Three grids:

- **lambert**: a Lambert grid on WRF's 6,370 km sphere over New Zealand, the function's own use. It holds 60 random
  points and probes 0.3, 0.45, 0.55 and 0.7 of a cell beyond each of the four edges. The probes are placed with
  pyproj and stored as MET stores them (float32 latitude and longitude, then projected back), so exact ties and
  exact half-cell edges cannot be delivered on it.
- **latlon** and **latlon_desc**: a latitude-longitude grid with spacings exact in binary, with latitude stored
  ascending and descending. They hold exact ties above even and odd indices, and exact half-cell edges. The west side
  is left out: MET takes longitude modulo 360 (``LatLonGrid::latlon_to_xy``), so on a regional grid it rejects any
  point west of the first column's centre. That is a property of MET's lat/lon grids, not of nearest-cell matching.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import netCDF4
import numpy as np
import pyproj

OUT = Path(__file__).with_name('met_nearest.json')
MET_VERSION = 'V12.2.2'
TIME = {
    'init_time': '20230101_000000',
    'init_time_ut': '1672531200',
    'valid_time': '20230101_000000',
    'valid_time_ut': '1672531200',
}

CONFIG = '''model = "M"; obtype = "O";
fcst = {{ field = [ {{ name = "CID"; level = "{level}"; cat_thresh = [ >0 ]; }} ]; }}
obs  = {{ field = [ {{ name = "TMP"; level = "Z2"; cat_thresh = [ >0 ]; }} ]; }}
message_type = [ "ADPSFC" ];
obs_window = {{ beg = -3600; end = 3600; }}
interp = {{ vld_thresh = 1.0; shape = SQUARE; type = [ {{ method = NEAREST; width = 1; }} ]; }}
output_flag = {{ mpr = BOTH; }}
duplicate_flag = NONE;
output_prefix = "";
'''

# Lambert: tangent at 41.236 S, on New Zealand's central meridian of 174.7 E, 12 km cells on WRF's sphere
LCC = {'lat_1': -41.236, 'lon_0': 174.7, 'nx': 30, 'ny': 20, 'd': 12000.0}
LCC_CRS = pyproj.CRS.from_proj4(
    f'+proj=lcc +lat_1={LCC["lat_1"]} +lat_2={LCC["lat_1"]} +lat_0={LCC["lat_1"]} +lon_0={LCC["lon_0"]} '
    '+a=6370000 +b=6370000 +units=m +no_defs'
)
# lat/lon: spacings exact in binary
LL = {'lon_ll': 170.0, 'lat_ll': -40.0, 'dlon': 0.25, 'dlat': 0.5, 'nlon': 21, 'nlat': 9}


def cell_ids(ny, nx):
    return np.arange(ny)[:, None] * nx + np.arange(nx)[None, :]


def met(env, work, fcst, points, level):
    """Run ascii2nc and point_stat; return {sid: cell id} for the points MET kept.

    A point absent from MET's matched pairs counts as off the grid only because MET's log says so: the off-grid count
    must equal the number missing.
    """
    sids = [p[0] for p in points]
    if len(set(sids)) != len(sids):
        raise SystemExit('station ids must be unique: MET matches a point to its id')
    with open(work / 'obs.txt', 'w') as o:
        for sid, lon, lat in points:
            o.write(f'ADPSFC {sid} 20230101_000000 {lat!r} {lon!r} 0 TMP 2 2 NA 1.0\n')
    # the executables come from the MET environment the caller named
    ascii2nc = [f'{env}/bin/ascii2nc', work / 'obs.txt', work / 'obs.nc', '-v', '1']
    subprocess.run(ascii2nc, check=True, capture_output=True)  # noqa: S603
    (work / 'ps.conf').write_text(CONFIG.format(level=level))
    out = work / 'out'
    out.mkdir(exist_ok=True)
    for p in out.iterdir():
        p.unlink()
    point_stat = [f'{env}/bin/point_stat', fcst, work / 'obs.nc', work / 'ps.conf', '-outdir', out, '-v', '3']
    r = subprocess.run(point_stat, capture_output=True, text=True)  # noqa: S603
    if r.returncode:
        raise SystemExit(r.stdout[-3000:] + r.stderr[-3000:])
    for line in r.stdout.splitlines():
        if re.search('Grid Definition|off the grid|matched pairs', line):
            print(line)
    rows = [line.split() for line in open(next(out.glob('*_mpr.txt')))]
    h = rows[0]
    kept = {}
    for row in rows[1:]:
        v = float(row[h.index('FCST')])
        if v != int(v):
            raise SystemExit(f'MET printed a non-integer cell id {row[h.index("FCST")]}')
        kept[row[h.index('OBS_SID')]] = int(v)
    off_grid = int(re.search(r'Rejected: off the grid\s*=\s*(\d+)', r.stdout).group(1))
    missing = len(points) - len(kept)
    if off_grid != missing:
        raise SystemExit(f'{missing} points missing from the matched pairs, but {off_grid} off the grid')
    return kept


def lambert_case(env, work):
    nx, ny, d = LCC['nx'], LCC['ny'], LCC['d']
    gx, gy = (np.arange(nx) - 14.3) * d, (np.arange(ny) - 9.6) * d
    inv = pyproj.Transformer.from_crs(LCC_CRS, 'EPSG:4326', always_xy=True)
    fwd = pyproj.Transformer.from_crs('EPSG:4326', LCC_CRS, always_xy=True)
    lon0, lat0 = inv.transform(gx[0], gy[0])
    fcst = work / 'lambert.nc'
    with netCDF4.Dataset(fcst, 'w', format='NETCDF4_CLASSIC') as f:
        f.setncatts(
            {
                'MET_version': MET_VERSION,
                'Projection': 'Lambert Conformal',
                'hemisphere': 'S',
                'scale_lat_1': repr(LCC['lat_1']),
                'scale_lat_2': repr(LCC['lat_1']),
                'lat_pin': repr(float(lat0)),
                'lon_pin': repr(float(lon0)),
                'x_pin': '0.0',
                'y_pin': '0.0',
                'lon_orient': repr(LCC['lon_0']),
                'd_km': repr(d / 1000.0),
                'r_km': '6370.0',
                'nx': f'{nx}',
                'ny': f'{ny} grid_points',
            }
        )
        f.createDimension('lat', ny)
        f.createDimension('lon', nx)
        v = f.createVariable('CID', 'f8', ('lat', 'lon'), fill_value=-9999.0)
        v.setncatts({'name': 'CID', 'long_name': 'cell id', 'level': 'SFC', 'units': '1', **TIME})
        v[:] = cell_ids(ny, nx)
    rng = np.random.default_rng(3)
    frac = [(f'r{k}', rng.uniform(0, nx - 1), rng.uniform(0, ny - 1)) for k in range(60)]
    for b in (0.3, 0.45, 0.55, 0.7):
        frac += [(f'W{b}', -b, 9.2), (f'E{b}', nx - 1 + b, 9.2), (f'S{b}', 14.2, -b), (f'N{b}', 14.2, ny - 1 + b)]
    points, sx, sy = [], [], []
    for sid, fx, fy in frac:
        lon, lat = inv.transform(gx[0] + fx * d, gy[0] + fy * d)
        lon32, lat32 = float(np.float32(lon)), float(np.float32(lat))  # what ascii2nc stores
        points.append((sid, lon32, lat32))
        px, py = fwd.transform(lon32, lat32)
        sx.append(px)
        sy.append(py)
    kept = met(env, work, fcst, points, '(*,*)')
    return case('lambert', gx, gy, points, sx, sy, kept)


def write_latlon(fcst, lon, gy):
    """MET's own lat/lon format, which stores latitude ascending."""
    nx, ny = len(lon), len(gy)
    with netCDF4.Dataset(fcst, 'w', format='NETCDF4_CLASSIC') as f:
        f.setncatts(
            {
                'MET_version': MET_VERSION,
                'Projection': 'LatLon',
                'lat_ll': f'{LL["lat_ll"]!r} degrees_north',
                'lon_ll': f'{LL["lon_ll"]!r} degrees_east',
                'delta_lat': f'{LL["dlat"]!r} degrees',
                'delta_lon': f'{LL["dlon"]!r} degrees',
                'Nlat': f'{ny} grid_points',
                'Nlon': f'{nx} grid_points',
            }
        )
        f.createDimension('lat', ny)
        f.createDimension('lon', nx)
        v = f.createVariable('CID', 'f8', ('lat', 'lon'), fill_value=-9999.0)
        v.setncatts({'name': 'CID', 'long_name': 'cell id', 'level': 'SFC', 'units': '1', **TIME})
        v[:] = cell_ids(ny, nx)


def write_cf(fcst, lon, gy):
    """A CF file with latitude stored as given (here north-first). MET flips it; each cell keeps its stored id."""
    nx, ny = len(lon), len(gy)
    with netCDF4.Dataset(fcst, 'w', format='NETCDF3_CLASSIC') as f:
        f.Conventions = 'CF-1.6'
        f.createDimension('time', 1)
        f.createDimension('lat', ny)
        f.createDimension('lon', nx)
        t = f.createVariable('time', 'f8', ('time',))
        t.units, t.standard_name = 'seconds since 1970-01-01 00:00:00', 'time'
        t[:] = [1672531200]
        la = f.createVariable('lat', 'f8', ('lat',))
        la.units, la.standard_name = 'degrees_north', 'latitude'
        la[:] = gy
        lo = f.createVariable('lon', 'f8', ('lon',))
        lo.units, lo.standard_name = 'degrees_east', 'longitude'
        lo[:] = lon
        v = f.createVariable('CID', 'f8', ('time', 'lat', 'lon'), fill_value=-9999.0)
        v.long_name, v.units = 'cell id', '1'
        v[0] = cell_ids(ny, nx)


def latlon_case(env, work, descending):
    lon = LL['lon_ll'] + LL['dlon'] * np.arange(LL['nlon'])
    lat = LL['lat_ll'] + LL['dlat'] * np.arange(LL['nlat'])
    gy = lat[::-1] if descending else lat
    name = 'latlon_desc' if descending else 'latlon'
    fcst = work / f'{name}.nc'
    if descending:
        write_cf(fcst, lon, gy)
        level = '(0,*,*)'
    else:
        write_latlon(fcst, lon, gy)
        level = '(*,*)'
    nx, ny = len(lon), len(lat)
    rng = np.random.default_rng(4)
    frac = [(f'r{k}', rng.uniform(0, nx - 1), rng.uniform(0, ny - 1)) for k in range(20)]
    for k in (8, 9):  # ties above an even and an odd index
        frac += [(f'tx{k}', k + 0.5, 4.0), (f'ty{k - 4}', 10.0, k - 4 + 0.5), (f'txy{k}', k + 0.5, k - 4 + 0.5)]
    for b in (0.45, 0.5, 0.55):  # no west probes: see the module docstring
        frac += [(f'E{b}', nx - 1 + b, 4.0), (f'S{b}', 10.0, -b), (f'N{b}', 10.0, ny - 1 + b)]
    # fractions count from the lowest longitude and latitude, whatever the storage order. Every point is stored as
    # ascii2nc stores it (float32), so the test sees what MET read; the ties and edges must survive that exactly.
    points = []
    for sid, fx, fy in frac:
        lo_, la_ = LL['lon_ll'] + fx * LL['dlon'], LL['lat_ll'] + fy * LL['dlat']
        lo32, la32 = float(np.float32(lo_)), float(np.float32(la_))
        exact_needed = sid.startswith('t') or sid.endswith('0.5')  # the ties and the exact half-cell edges
        if exact_needed and (lo32 != lo_ or la32 != la_):
            raise SystemExit(f'probe {sid} is not exact in float32, so MET would not see the intended point')
        points.append((sid, lo32, la32))
    kept = met(env, work, fcst, points, level)
    return case(name, lon, gy, points, [p[1] for p in points], [p[2] for p in points], kept)


def case(name, gx, gy, points, sx, sy, kept):
    return {
        'name': name,
        'gx': [float(v) for v in gx],
        'gy': [float(v) for v in gy],
        'points': [
            {'sid': p[0], 'sx': float(x), 'sy': float(y), 'met_cell': kept.get(p[0])}
            for p, x, y in zip(points, sx, sy, strict=True)
        ],
    }


def main():
    env = Path(sys.argv[1]).expanduser()
    r = subprocess.run([f'{env}/bin/point_stat', '--version'], capture_output=True, text=True)  # noqa: S603
    started = re.search(r'Start point_stat V\S+', r.stdout + r.stderr)
    if not started or started.group(0) != f'Start point_stat {MET_VERSION}':
        raise SystemExit(f'point_stat is not MET {MET_VERSION}: {(r.stdout + r.stderr)[:200]}')
    package = json.loads(next((env / 'conda-meta').glob('metplus-*.json')).read_text())
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        cases = [lambert_case(env, work), latlon_case(env, work, False), latlon_case(env, work, True)]
    ref = {
        'source': f'MET Point-Stat, interp NEAREST, width 1 ({started.group(0)})',
        'package': f'conda-forge {package["name"]} {package["version"]} build {package["build"]}',
        'licence': 'Apache-2.0 (MET LICENSE.md at tag v12.2.2; conda metadata: ' + package.get('license', '?') + ')',
        'generator': Path(__file__).name,
        'note': 'met_cell is the cell id (iy * nx + ix, in the stored order of gx and gy) MET chose, or null where '
        'MET put the point off the grid. Compare with nearest_cells(gx, gy, sx, sy, edge_cells=0).',
        'cases': cases,
    }
    OUT.write_text(json.dumps(ref, indent=1) + '\n')
    for c in cases:
        n_kept = sum(p['met_cell'] is not None for p in c['points'])
        print(f'{c["name"]}: {len(c["points"])} points, {n_kept} kept by MET')


if __name__ == '__main__':
    main()
