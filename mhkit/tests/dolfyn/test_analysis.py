from . import test_read_adp as tr, test_read_adv as tv
from mhkit.tests.dolfyn.base import (
    load_netcdf as load,
    save_netcdf as save,
    assert_allclose,
)
from mhkit.dolfyn import VelBinner, read_example
import mhkit.dolfyn.adv.api as avm
import mhkit.dolfyn.adp.api as apm
import unittest
import pytest
import numpy as np
import xarray as xr

make_data = False


class analysis_testcase(unittest.TestCase):
    @classmethod
    def setUpClass(self):
        self.adv1 = tv.dat.copy(deep=True)
        self.adv2 = read_example("vector_burst_mode01.VEC", nens=90)
        self.adv_tool = VelBinner(n_bin=self.adv1.fs, fs=self.adv1.fs)

        self.adp = tr.dat_sig.copy(deep=True)
        with pytest.warns(UserWarning):
            self.adp_tool = VelBinner(
                n_bin=self.adp.fs * 20, fs=self.adp.fs, n_fft=self.adp.fs * 40
            )

    @classmethod
    def tearDownClass(self):
        pass

    def test_do_func(self):
        ds_vec = self.adv_tool.bin_average(self.adv1)
        ds_vec = self.adv_tool.bin_variance(self.adv1, out_ds=ds_vec)

        # test non-integer bin sizes
        mean_test = self.adv_tool.mean(self.adv1["vel"].values, n_bin=ds_vec.fs * 1.01)

        ds_sig = self.adp_tool.bin_average(self.adp)
        ds_sig = self.adp_tool.bin_variance(self.adp, out_ds=ds_sig)

        if make_data:
            save(ds_vec, "vector_data01_avg.nc")
            save(ds_sig, "BenchFile01_avg.nc")
            return

        assert np.sum(mean_test - ds_vec.vel.values) == 0, "Mean test failed"
        assert_allclose(ds_vec, load("vector_data01_avg.nc"), atol=1e-6)
        assert_allclose(ds_sig, load("BenchFile01_avg.nc"), atol=1e-6)

    def test_calc_func(self):
        c = self.adv_tool
        c2 = self.adp_tool

        test_ds = type(self.adv1)()
        test_ds_adp = type(self.adp)()

        test_ds["acov"] = c.autocovariance(self.adv1.vel)
        test_ds["tke_vec_detrend"] = c.turbulent_kinetic_energy(
            self.adv1.vel, detrend=True
        )
        test_ds["tke_vec_demean"] = c.turbulent_kinetic_energy(
            self.adv1.vel, detrend=False
        )
        test_ds["psd"] = c.power_spectral_density(
            self.adv1.vel, freq_units="Hz", pct_overlap=0
        )

        # Test ADCP single vector spectra, cross-spectra to test radians code
        test_ds_adp["psd_b5"] = c2.power_spectral_density(
            self.adp.vel_b5.isel(range_b5=5),
            freq_units="rad",
            window="hamming",
            pct_overlap=0,
        )
        test_ds_adp["tke_b5"] = c2.turbulent_kinetic_energy(self.adp.vel_b5)

        if make_data:
            save(test_ds, "vector_data01_func.nc")
            save(test_ds_adp, "BenchFile01_func.nc")
            return

        assert_allclose(test_ds, load("vector_data01_func.nc"), atol=1e-6)
        assert_allclose(test_ds_adp, load("BenchFile01_func.nc"), atol=1e-6)

    def test_adv_turbulence(self):
        dat = tv.dat.copy(deep=True)
        bnr = avm.ADVBinner(n_bin=20.0, fs=dat.fs)
        tdat = bnr.bin_average(dat)
        tdat["psd"] = bnr.power_spectral_density(
            dat["vel"],
            freq_units="rad",
            window="hann",
        )

        tdat["stress_detrend"] = bnr.reynolds_stress(dat["vel"])
        tdat["stress_demean"] = bnr.reynolds_stress(dat["vel"], detrend=False)
        tdat["csd"] = bnr.cross_spectral_density(
            dat["vel"], freq_units="rad", window="hann", n_fft_coh=10
        )
        tdat["LT83"] = bnr.dissipation_rate_LT83(tdat["psd"], tdat.velds.U_mag)
        tdat["noise"] = bnr.doppler_noise_level(tdat["psd"], pct_fN=0.8)
        tdat["LT83_noise"] = bnr.dissipation_rate_LT83(
            tdat["psd"], tdat.velds.U_mag, noise=tdat["noise"]
        )
        tdat["SF"] = bnr.dissipation_rate_SF(dat["vel"][0], tdat.velds.U_mag)
        tdat["stress_vec"] = bnr.reynolds_stress(dat["vel"])
        tdat["tke_vec"] = bnr.turbulent_kinetic_energy(dat["vel"], noise=tdat["noise"])
        tdat["TE01"] = bnr.dissipation_rate_TE01(dat, tdat)
        acov = bnr.autocovariance(dat["vel"])
        tdat["L"] = bnr.integral_length_scales(acov, tdat.velds.U_mag)
        slope_check = bnr.check_turbulence_cascade_slope(
            tdat["psd"][-1].mean("time_psd"), freq_range=[10, 100]
        )
        tdat["psd_noise"] = bnr.power_spectral_density(
            dat["vel"], freq_units="rad", noise=[0.06, 0.04, 0.01], pct_overlap=0
        )

        if make_data:
            save(tdat, "vector_data01_bin.nc")
            return

        assert np.round(slope_check[0].values, 4), 0.1713
        assert_allclose(tdat, load("vector_data01_bin.nc"), atol=1e-6)

    def test_adcp_turbulence(self):
        dat = tr.dat_sig_tide.copy(deep=True)
        dat.velds.rotate2("earth")
        dat.attrs["principal_heading"] = apm.calc_principal_heading(
            dat.vel.mean("range")
        )
        bnr = apm.ADPBinner(n_bin=20.0, fs=dat.fs, diff_style="centered")
        U_mag = dat.velds.U_mag
        dat["U_mag"] = U_mag
        tdat = bnr.bin_average(dat)

        tdat["dudz"] = bnr.dudz(tdat["vel"])
        tdat["dvdz"] = bnr.dvdz(tdat["vel"])
        tdat["dwdz"] = bnr.dwdz(tdat["vel"])
        tdat["tau2"] = bnr.shear_squared(tdat["vel"])
        tdat["I"] = tdat.velds.I
        tdat["ti"] = bnr.turbulence_intensity(U_mag, detrend=False)
        dat.velds.rotate2("beam")

        tdat["psd"] = bnr.power_spectral_density(
            dat["vel_b5"].isel(range_b5=len(dat["range_b5"]) // 2),
            freq_units="Hz",
            pct_overlap=0,
        )
        tdat["noise"] = bnr.doppler_noise_level(tdat["psd"], pct_fN=0.8)
        tdat["stress_vec4"] = bnr.reynolds_stress_4beam(
            dat, noise=tdat["noise"], orientation="up", beam_angle=25
        )  # upvp is always nan here
        tdat["tke_vec5"], tdat["stress_vec5"] = bnr.stress_tensor_5beam(
            dat, noise=tdat["noise"], orientation="up", beam_angle=25, tke_only=False
        )
        # Back in "inst" coordinate frame now
        dat.velds.rotate2("beam")

        # This needs U_mag in principal direction
        tdat["ti_noise"] = bnr.turbulence_intensity(
            U_mag, detrend=False, noise=tdat["noise"]
        )
        # This is "negative" for this code check
        tdat["wpwp"] = bnr.turbulent_kinetic_energy(dat["vel_b5"], noise=tdat["noise"])
        tdat["dissipation_rate_LT83"] = bnr.dissipation_rate_LT83(
            tdat["psd"],
            tdat["U_mag"].isel(range=len(dat["range"]) // 2),
            freq_range=[0.2, 0.4],
        )
        tdat["dissipation_rate_LT83_noise"] = bnr.dissipation_rate_LT83(
            tdat["psd"],
            tdat["U_mag"].isel(range=len(dat["range"]) // 2),
            freq_range=[0.2, 0.4],
            noise=tdat["noise"],
        )
        (
            tdat["dissipation_rate_SF"],
            tdat["noise_SF"],
            tdat["D_SF"],
        ) = bnr.dissipation_rate_SF(dat["vel"].isel(dir=2), r_range=[1, 5])

        slope_check = bnr.check_turbulence_cascade_slope(
            tdat["psd"].mean("time_psd"), freq_range=[0.4, 4]
        )
        # Check noise subtraction in psd function
        psd_noise = bnr.power_spectral_density(
            dat["vel_b5"].isel(range_b5=len(dat["range_b5"]) // 2),
            freq_units="Hz",
            noise=0.0001,
            pct_overlap=0.5,
        )
        tdat["psd_noise"] = psd_noise.rename({"time_psd": "time_psd_50pct"})
        tdat["friction_vel"] = bnr.friction_velocity(
            tdat, upwp_=tdat["stress_vec5"].sel(tau="upwp_"), z_inds=slice(1, 5), H=50
        )

        if make_data:
            save(tdat, "Sig1000_tidal_bin.nc")
            return

        with pytest.raises(Exception):
            bnr.calc_psd(dat["vel"], freq_units="Hz", noise=0.01)

        with pytest.raises(Exception):
            bnr.calc_psd(dat["vel"][0], freq_units="Hz", noise=0.01)

        assert np.round(slope_check[0].values, 4), -1.0682

        assert_allclose(tdat, load("Sig1000_tidal_bin.nc"), atol=1e-6)

    def test_stress_tensor_5beam_known_stresses(self):
        # Project known velocity fluctuations onto five beams of a slightly
        # tilted instrument, then recover their variances and covariances
        n_bin = 20
        phase = 2 * np.pi * np.arange(n_bin) / n_bin
        e = np.sqrt(2) * np.cos(np.outer([1, 2, 3], phase))  # orthonormal
        uvw = np.array([[1, 0, 0], [0.3, 0.5, 0], [-0.2, -0.2, 0.3]]) @ e
        cov = uvw @ uvw.T / n_bin

        s, c = np.sin(np.deg2rad(25)), np.cos(np.deg2rad(25))
        # Signature beams 1 to 5: +x, -y, -x, +y, vertical
        beams = np.array([[s, 0, c], [0, -s, c], [-s, 0, c], [0, s, c], [0, 0, 1]])
        bnr = apm.ADPBinner(n_bin=n_bin, fs=1)

        for pitch, roll in [(0.5, 0), (0, 0.5)]:
            tilt = np.deg2rad([roll, -pitch, 0])
            vel = (beams + np.cross(tilt, beams)) @ uvw

            dat = tr.dat_sig_tide.copy(deep=True)
            dat.velds.rotate2("beam")
            _, n_range, n_time = dat["vel"].shape
            vel = np.tile(vel, n_time // n_bin + 1)[:, :n_time]
            vel = np.repeat(vel[:, None, :], n_range, axis=1)
            dat["vel"] = dat["vel"].copy(data=vel[:4])
            dat["vel_b5"] = dat["vel_b5"].copy(data=vel[4])
            dat["pitch"] = dat["pitch"].copy(data=np.full(n_time, pitch))
            dat["roll"] = dat["roll"].copy(data=np.full(n_time, roll))

            tke, stress = bnr.stress_tensor_5beam(
                dat, noise=np.zeros(1), orientation="up", beam_angle=25
            )
            np.testing.assert_allclose(tke.sel(tke="upup_"), cov[0, 0], atol=1e-3)
            np.testing.assert_allclose(tke.sel(tke="wpwp_"), cov[2, 2], atol=1e-3)
            np.testing.assert_allclose(stress.sel(tau="upwp_"), cov[0, 2], atol=1e-3)
            np.testing.assert_allclose(stress.sel(tau="vpwp_"), cov[1, 2], atol=1e-3)
            # The published v'v' keeps a small term in pitch
            atol = 1e-2 if pitch else 1e-3
            np.testing.assert_allclose(tke.sel(tke="vpvp_"), cov[1, 1], atol=atol)

    def test_dissipation_rate_SF_known_dissipation(self):
        # Velocities with exactly D(r) = 2.1 * (eps * r) ** (2 / 3) + 2 * noise ** 2
        eps, noise, n_bin = 1e-5, 0.02, 64
        rng = np.arange(1, 21) * 0.5
        r23 = np.abs(rng[:, None] - rng) ** (2 / 3)
        cov = rng[:, None] ** (2 / 3) + rng ** (2 / 3) - r23
        cov = 2.1 * eps ** (2 / 3) / 2 * cov + noise**2 * np.eye(rng.size)
        phase = 2 * np.pi * np.outer(np.arange(1, 11), np.arange(n_bin)) / n_bin
        modes = np.sqrt(2) * np.concatenate((np.cos(phase), np.sin(phase)))
        vel = xr.DataArray(
            np.linalg.cholesky(cov) @ modes,
            coords={"range": rng, "time": np.arange(n_bin, dtype=float)},
            dims=("range", "time"),
        )

        bnr = apm.ADPBinner(n_bin=n_bin, fs=1)
        out, out_noise, _ = bnr.dissipation_rate_SF(vel, r_range=[1, 5])
        np.testing.assert_allclose(out[10:], eps, rtol=1e-6)
        np.testing.assert_allclose(out_noise[10:], noise, rtol=1e-6)
