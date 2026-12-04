import mhkit.dolfyn.io.api as io
from mhkit.dolfyn import time
from xarray.testing import assert_allclose as _assert_allclose
from os.path import abspath, dirname, join, normpath, relpath
import numpy as np


def rfnm(filename):
    testdir = dirname(abspath(__file__))
    datadir = normpath(
        join(testdir, relpath("../../../examples/data/dolfyn/test_data/"))
    )
    return datadir + "/" + filename


def exdt(filename):
    testdir = dirname(abspath(__file__))
    exdir = normpath(join(testdir, relpath("../../../examples/data/dolfyn/")))
    return exdir + "/" + filename


def assert_allclose(dat0, dat1, *args, **kwargs):
    # For problematic time check (memory leaks?)
    for v in dat0.variables:
        if v in dat1.variables:
            if np.issubdtype(dat0[v].dtype, np.datetime64):
                if v in dat0.dims:
                    dat0 = dat0.assign_coords({v: time.dt64_to_epoch(dat0[v])})
                else:
                    dat0[v] = time.dt64_to_epoch(dat0[v])
            if np.issubdtype(dat1[v].dtype, np.datetime64):
                if v in dat1.dims:
                    dat1 = dat1.assign_coords({v: time.dt64_to_epoch(dat1[v])})
                else:
                    dat1[v] = time.dt64_to_epoch(dat1[v])
    # Check coords and data_vars
    _assert_allclose(dat0, dat1, *args, **kwargs)

    # Check attributes
    mismatch = []
    for nm in dat0.attrs:
        # Ignore datatype
        if nm in dat1.attrs:
            if str(dat0.attrs[nm]) != str(dat1.attrs[nm]):
                mismatch.append(nm)
        else:
            mismatch.append(nm)
    if mismatch:
        raise ValueError(f"The following attributes do not match: {mismatch}.")


def load_netcdf(name, *args, **kwargs):
    return io.load(rfnm(name), *args, **kwargs)


def save_netcdf(data, name, *args, **kwargs):
    io.save(data, rfnm(name), *args, **kwargs)


def load_matlab(name, *args, **kwargs):
    return io.load_mat(rfnm(name), *args, **kwargs)


def save_matlab(data, name, *args, **kwargs):
    io.save_mat(data, rfnm(name), *args, **kwargs)
