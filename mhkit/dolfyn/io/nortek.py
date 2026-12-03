import warnings
import logging
import numpy as np
from struct import unpack
from pathlib import Path

from ...utils import time_utils as time
from . import base
from . import nortek_defs as defs
from . import nortek_lib as lib
from ...utils.binning_tools import tools as tbx
from ..rotate.vector import _calc_omat
from ..rotate.base import _set_coords
from ..rotate import api as rot


def read_nortek(filename, userdata=True, debug=False, nens=None, **kwargs):
    """
    Read a classic Nortek (AWAC and Vector) datafile

    Parameters
    ----------
    filename : string
      Filename of Nortek file to read.
    userdata : bool, or string of userdata.json filename
      Whether to read the '<base-filename>.userdata.json' file.
      Default = True
    debug : bool
      Logs debugger ouput if true. Default = False
    nens : None, int or 2-element tuple (start, stop)
      Number of pings or ensembles to read from the file.
      Default is None, read entire file

    Returns
    -------
    ds : xarray.Dataset
      An xarray dataset from the binary instrument data
    """

    # Start debugger logging
    if debug:
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        filepath = Path(filename)
        logfile = filepath.with_suffix(".dolfyn.log")
        logging.basicConfig(
            filename=str(logfile),
            filemode="w",
            level=logging.NOTSET,
            format="%(name)s - %(levelname)s - %(message)s",
        )

    userdata = base._find_userdata(filename, userdata)

    rdr = _NortekReader(filename, debug=debug, nens=nens)
    rdr.readfile()
    rdr.cleanup()
    dat = rdr.data

    # Remove trailing nan's in time and orientation data
    dat = base._handle_nan(dat)

    # Search for missing timestamps and interpolate them
    coords = dat["coords"]
    t_list = [t for t in coords if "time" in t]
    for ky in t_list:
        tdat = coords[ky]
        tdat[tdat == 0] = np.nan
        if np.isnan(tdat).any():
            tag = ky.lstrip("time")
            warnings.warn(
                f"Zero/NaN values found in '{ky}'. Interpolating and "
                "extrapolating them. To identify which values were filled later, "
                f"look for 0 values in 'status{tag}'"
            )
            tdat = time._fill_time_gaps(tdat, sample_rate_hz=dat["attrs"]["fs"])
        coords[ky] = time.epoch_to_dt64(tdat).astype("datetime64[ns]")

    # Apply rotation matrix and declination
    rotmat = None
    declin = None
    for nm in userdata:
        if "rotmat" in nm:
            rotmat = userdata[nm]
        elif "dec" in nm:
            declin = userdata[nm]
        else:
            dat["attrs"][nm] = userdata[nm]

    # Create xarray dataset from upper level dictionary
    ds = base._create_dataset(dat)
    ds = _set_coords(ds, ref_frame=ds.coord_sys)

    if "orientmat" not in ds:
        if "vector" in ds.attrs["inst_model"].lower():
            orientation_down = ds.attrs["orientation_down"]
        else:
            orientation_down = None
        ds["orientmat"] = _calc_omat(
            ds["time"],
            ds["heading"],
            ds["pitch"],
            ds["roll"],
            orientation_down,
        )

    if rotmat is not None:
        rot.set_inst2head_rotmat(ds, rotmat, inplace=True)
    if declin is not None:
        rot.set_declination(ds, declin, inplace=True)

    # Close handler
    if debug:
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
            handler.close()

    return ds


class _NortekReader:
    """
    A class for reading reading nortek binary files.
    This reader currently only supports AWAC and Vector data formats.

    Parameters
    ----------
    fname : string
      Nortek filename to read.
    endian : {'<','>'} (optional)
      Specifies if the file is in 'little' or 'big' endian format. By
      default the reader will attempt to determine this.
    debug : {True, False*} (optional)
      Print debug/progress information?
    bufsize : int
      The size of the read buffer to use. Default = 100000
    nens : None, int or 2-element tuple (start, stop)
      Number of pings or ensembles to read from the file.
      Default is None, read entire file
    """

    _lastread = [None, None, None, None, None]
    fun_map = {
        "0x00": "read_user_cfg",  # User configuration
        "0x01": "read_aqd",  # Aquadopp velocity
        "0x04": "read_hdr_cfg",  # Header configuration
        "0x05": "read_hdw_cfg",  # Hardware configuration
        "0x06": "read_aqd_diag_hdr",  # Aquadopp diagnostics header
        "0x07": "read_vec_check",  # Vector probe check
        "0x10": "read_vec",  # Vector velocity
        "0x11": "read_vec_sys",  # Vector system data
        "0x12": "read_vec_hdr",  # Vector header
        "0x20": "read_awac_profile",  # AWAC profile
        "0x21": "read_aqd_profile",  # Aquadopp profiler velocity
        "0x2a": "read_aqd_profile_hr",  # Aquadopp profiler high-res velocity
        "0x30": "read_awac_waves",  # AWAC and Aquadopp waves
        "0x31": "read_awac_waves_hdr",  # AWAC and Aquadopp waves header
        "0x36": "read_awac_waves",  # AWAC waves + "SUV"
        "0x42": "read_awac_stage",  # AWAC stage data (altimeter AST)
        "0x71": "read_imu",  # Vector IMU
        "0x80": "read_aqd",  # Aquadopp diagnostics
        "0x81": "read_aqd_mag",  # Aquadopp with magnetometer
    }
    # Size in bytes of all data packets if set
    size_map = {
        "0x00": 512,  # User configuration
        "0x01": 48,  # Aquadopp velocity
        "0x04": 224,  # Header configuration
        "0x05": 48,  # Hardware configuration
        "0x06": 36,  # Aquadopp diagnostics header
        "0x07": None,  # Vector probe check
        "0x10": 24,  # Vector velocity
        "0x11": 28,  # Vector system data
        "0x12": 42,  # Vector header
        "0x20": None,  # AWAC profile
        "0x21": None,  # Aquadopp profiler velocity
        "0x2a": None,  # Aquadopp profiler high-res velocity
        "0x30": 24,  # AWAC and Aquadopp waves
        "0x31": 60,  # AWAC and Aquadopp waves header
        "0x36": 24,  # AWAC waves + "SUV"
        "0x42": None,  # AWAC stage data (altimeter AST)
        "0x71": None,  # Vector IMU (this varies between 72 and 86)
        "0x80": 48,  # Aquadopp diagnostics
        "0x81": 48,  # Aquadopp with magnetometer
    }

    def __init__(
        self,
        fname,
        endian=None,
        debug=False,
        bufsize=100000,
        nens=None,
    ):
        self.fname = fname
        self._bufsize = bufsize
        self.f = open(base._abspath(fname), "rb", 1000)
        self.filesize  # initialize the filesize.
        self.debug = debug
        self.c = 0
        self._dtypes = []
        self._n_start = 0
        try:
            len(nens)
        except TypeError:
            # not a tuple, so we assume None or int
            self.n_ens = nens
        else:
            if len(nens) != 2:
                raise TypeError("nens must be: None (), int, or len 2")
            warnings.warn(
                "A 'start ensemble' is not yet supported "
                "for the Nortek reader. This function will read "
                "the entire file, then crop the beginning at "
                "nens[0]."
            )
            self.n_ens = nens[1]
            self._n_start = nens[0]
        if endian is None:
            if unpack("<HH", self.read(4)) == (1445, 24):
                endian = "<"
            elif unpack(">HH", self.read(4)) == (1445, 24):
                endian = ">"
            else:
                raise Exception(
                    "I/O error: could not determine the "
                    "'endianness' of the file.  Are you sure this is a Nortek "
                    "file?"
                )
        self.endian = endian
        self.f.seek(0, 0)

        # This is the configuration data:
        self.config = {}
        err_msg = "I/O error: The file does not " "appear to be a Nortek data file."
        # Read the header:
        if self.read_id() == 5:
            self.read_hdw_cfg()
        else:
            raise Exception()
        if self.read_id() == 4:
            self.read_hdr_cfg()
        else:
            raise Exception(err_msg)
        if self.read_id() == 0:
            self.read_user_cfg()
        else:
            raise Exception(err_msg)
        # Initialize the instrument type:
        if self.config["hdw"]["serial_number"][0:3].upper() == "WPR":
            self._inst = "AWAC"
        elif self.config["hdw"]["serial_number"][0:3].upper() == "VEC":
            self._inst = "ADV"
        elif self.config["hdw"]["serial_number"][0:3].upper() in ["AQD", "PRF"]:
            self._inst = "AQD"  # Use AWAC configuration for Aquadopp
        # Run the appropriate initialization routine (e.g. init_ADV).
        getattr(self, "init_" + self._inst)()
        # Determine total number of samples by scanning through the file
        if nens is None:
            self.ensemble_count()

        self.f.close()  # This has a small buffer, so close it.
        # This has a large buffer...
        self.f = open(base._abspath(fname), "rb", bufsize)
        self.close = self.f.close
        if self.n_ens is not None:
            self.n_ensembles = self.n_ens

        da = self.data["attrs"]
        if (self.config["adv"]["n_burst"] > 0) and ("ADV" in da["inst_type"]):
            fs = round(self.config["fs"], 7)
            da["duty_cycle_n_burst"] = self.config["adv"]["n_burst"]
            da["duty_cycle_interval"] = self.config["burst_interval"]
            if fs > 1:
                burst_seconds = self.config["adv"]["n_burst"] / fs
            else:
                burst_seconds = round(1 / fs, 3)
            da["duty_cycle_description"] = (
                f"{burst_seconds} second bursts collected at {fs} Hz, "
                f"with bursts taken every {self.config['burst_interval'] / 60} minutes"
            )

        self.burst_start = np.zeros(self.n_ensembles, dtype="bool")
        da["fs"] = self.config["fs"]
        da["coord_sys"] = {"XYZ": "inst", "ENU": "earth", "beam": "beam"}[
            self.config["coord_sys_axes"]
        ]
        da["has_imu"] = 0  # Initiate attribute
        self._eof = self.pos
        if self.debug:
            logging.info("Init completed")

    @property
    def filesize(
        self,
    ):
        if not hasattr(self, "_filesz"):
            pos = self.pos
            self.f.seek(0, 2)
            # Seek to the end of the file to determine the filesize.
            self._filesz = self.pos
            self.f.seek(pos, 0)  # Return to the initial position.
        return self._filesz

    @property
    def pos(self):
        return self.f.tell()

    def init_ADV(self):
        dat = self.data = {
            "data_vars": {},
            "coords": {},
            "attrs": {},
            "units": {},
            "long_name": {},
            "standard_name": {},
            "sys": {},
        }
        da = dat["attrs"]
        dv = dat["data_vars"]
        da["inst_make"] = "Nortek"
        da["inst_model"] = "Vector"
        da["inst_type"] = "ADV"
        da["rotate_vars"] = ["vel"]
        dv["beam2inst_orientmat"] = self.config.pop("beam2inst_orientmat")
        self.config["fs"] = 512 / self.config["avg_interval"]
        da.update(self.config["usr"])
        da.update(self.config["adv"])
        da.update(self.config["hdr"])
        da.update(self.config["hdw"])

    def init_AWAC(self):
        dat = self.data = {
            "data_vars": {},
            "coords": {},
            "attrs": {},
            "units": {},
            "long_name": {},
            "standard_name": {},
            "sys": {},
        }
        da = dat["attrs"]
        dv = dat["data_vars"]
        da["inst_make"] = "Nortek"
        da["inst_model"] = "AWAC"
        da["inst_type"] = "ADCP"
        dv["beam2inst_orientmat"] = self.config.pop("beam2inst_orientmat")
        da["rotate_vars"] = ["vel"]
        if self.config["avg_interval"] <= 1:
            self.config["fs"] = 1 / (self.config["time_between_bursts"] / 512)
        else:
            self.config["fs"] = 1.0 / self.config["avg_interval"]
        da.update(self.config["usr"])
        da.update(self.config["adp"])
        if self.config["adp"]["wave_mode"] == "Enabled":
            da.update(self.config["waves"])
        da.update(self.config["hdr"])
        da.update(self.config["hdw"])

    def init_AQD(self):
        dat = self.data = {
            "data_vars": {},
            "coords": {},
            "attrs": {},
            "units": {},
            "long_name": {},
            "standard_name": {},
            "sys": {},
        }
        da = dat["attrs"]
        dv = dat["data_vars"]
        da["inst_make"] = "Nortek"
        da["inst_model"] = "Aquadopp"
        da["inst_type"] = "ADCP"
        dv["beam2inst_orientmat"] = self.config.pop("beam2inst_orientmat")
        da["rotate_vars"] = ["vel"]
        if self.config["avg_interval"] <= 1:
            self.config["fs"] = 1 / (self.config["time_between_bursts"] / 512)
        else:
            self.config["fs"] = 1.0 / self.config["avg_interval"]
        da.update(self.config["usr"])
        da.update(self.config["adp"])
        if self.config["adp"]["wave_mode"] == "Enabled":
            da.update(self.config["waves"])
        da.update(self.config["hdr"])
        da.update(self.config["hdw"])

    def _init_data(self, vardict):
        """Initialize the data object according to vardict.

        Parameters
        ----------
        vardict : (dict of :class:`<VarAttrs>`)
          The variable definitions in the :class:`<VarAttrs>` specify
          how to initialize each data variable.

        """
        shape_args = {"n": self.n_ensembles}
        try:
            shape_args["nbins"] = self.config["usr"]["n_bins"]
        except KeyError:
            pass
        for nm, va in list(vardict.items()):
            if va.group is None:
                # These have to stay separated.
                if nm not in self.data:
                    self.data[nm] = va._empty_array(**shape_args)
            else:
                if nm not in self.data[va.group]:
                    self.data[va.group][nm] = va._empty_array(**shape_args)
                    self.data["units"][nm] = va.units
                    self.data["long_name"][nm] = va.long_name
                    if va.standard_name:
                        self.data["standard_name"][nm] = va.standard_name

    def read(self, nbyte):
        byts = self.f.read(nbyte)
        if not (len(byts) == nbyte):
            raise EOFError("Reached the end of the file")
        return byts

    def findnext(self):
        """Find the next data block by checking the sync byte(0xa5)"""
        func = lib._bitshift8
        func2 = np.uint8
        if self.endian == "<":
            func = np.uint8
            func2 = lib._bitshift8
        searching = False
        while True:
            val = unpack(self.endian + "H", self.read(2))[0]
            if np.array(val).astype(func) == 165:
                self.f.seek(-2, 1)
                return hex(func2(val))
            if self.debug and not searching:
                logging.debug("Scanning every 2 bytes for next datablock...")
                searching = True

    def read_id(self):
        """Read the next 'ID' from the file."""
        self._current_id = bts = self.read(2)
        tmp = unpack(self.endian + "BB", bts)
        if tmp[0] != 165:  # This catches a corrupted data block.
            if self.debug:
                logging.info(f"Position: {self.f.tell()}, codes: {tmp[0], hex(tmp[1])}")
                logging.warning(
                    "Incorrect data block sync code (%d, %d) found "
                    "in ping %d. Searching for next valid code..."
                    % (tmp[0], tmp[1], self.c)
                )
            val = int(self.findnext(), 0)
            self.f.seek(2, 1)
            if self.debug:
                logging.debug(f" ...FOUND {val} at position: {self.pos}.")
            return val
        return tmp[1]

    def readnext(self):
        # function id
        id = "0x%02x" % self.read_id()
        if id in self.fun_map:
            func_name = self.fun_map[id]
            out = getattr(self, func_name)()  # Should return None
            self._lastread = [func_name[5:]] + self._lastread[:-1]
            return out
        else:
            logging.warning("Unrecognized identifier: " + id)
            self.f.seek(-2, 1)
            return 10

    def readfile(self, nlines=None):
        print("Reading file %s ..." % self.fname)
        retval = None
        try:
            while not retval:
                if self.c == nlines:
                    break
                retval = self.readnext()
                if retval == 10:
                    self.findnext()
                    retval = None
                if self.c >= self.n_ensembles:
                    if "imu" in self._dtypes:
                        try:
                            self.readnext()
                        except:
                            pass
                    break
        except EOFError:
            if self.debug:
                logging.info(f" end of file at {self.pos} bytes.")
        else:
            if self.debug:
                logging.info(f" stopped at {self.pos} bytes.")
        self.c -= 1
        lib._crop_data(self.data, slice(0, self.c), self.n_ensembles)

    def ensemble_count(self):
        """Find the total number of ensembles in the datafile."""
        print("Scanning file %s ..." % self.fname)
        id_count = {}
        id_size = {}
        # Find the spacing, in bytes, between each sample set of pings
        while True:
            try:
                pos = self.pos
                nowid = self.read_id()  # read the ID
                # now read the next byte, which is the size of the data block
                # (except for vector velocity block)
                sz = 2 * unpack(self.endian + "H", self.read(2))[0]
                shift = sz - 4
                true_size = self.size_map["0x%02x" % nowid]
                if not sz or (true_size is not None):
                    shift = true_size - 4
                if nowid not in id_count:
                    id_count[nowid] = 1
                else:
                    id_count[nowid] += 1
                if nowid not in id_size:
                    id_size[nowid] = [sz]
                else:
                    id_size[nowid].append(sz)
                if self.debug and (id_count[nowid] <= 10):
                    logging.info(
                        f"Position: {self.f.tell()}, id: {hex(nowid)}, packet size: {shift+4}"
                    )
                self.f.seek(shift, 1)
                # If we get stuck in a while loop
                if self.pos == pos:
                    self.f.seek(2, 1)
            except EOFError:
                break

        # Return size of most common data block found
        n_ensembles = max(id_count.values())
        if not n_ensembles:
            raise Exception("No data blocks found in file.")
        else:
            self.n_ensembles = max(id_count.values())

    def read_user_cfg(self):
        """Read User configuration data block (0x00)"""
        cfg_u = self.config
        cfg_u["usr"] = {}
        cfg_u["adv"] = {}
        cfg_u["adp"] = {}
        cfg_u["waves"] = {}
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading user configuration (0x00) ping {self.c}"
            )
        # size is in # of words (1 word = 2 bytes)
        size = unpack(self.endian + "H", self.read(2))[0] * 2
        byts = self.read(size - 6)

        tmp = unpack(self.endian + "18H6s4HI9H90H80s48xH50x6H4xH2x2H2xH30x8H", byts)
        cfg_u["transmit_pulse_length_m"] = tmp[0]  # counts
        cfg_u["blank_dist"] = tmp[1]  # counts
        cfg_u["receive_length_m"] = tmp[2]  # counts
        cfg_u["time_between_pings"] = tmp[3]  # counts
        cfg_u["time_between_bursts"] = tmp[4]  # counts
        cfg_u["n_pings_per_burst"] = tmp[5]
        cfg_u["avg_interval"] = tmp[6]  # s
        cfg_u["usr"]["n_beams"] = int(tmp[7])
        time_ctrl_reg = lib._int2binarray(tmp[8], 16)
        # From the nortek system integrator manual
        # (note: bit numbering is zero-based)
        cfg_u["usr"]["profile_mode"] = ["single", "continuous"][int(time_ctrl_reg[1])]
        cfg_u["usr"]["burst_mode"] = ["burst", "continuous"][int(time_ctrl_reg[2])]
        cfg_u["usr"]["power_level"] = int(time_ctrl_reg[5] + 2 * time_ctrl_reg[6] + 1)
        cfg_u["usr"]["sync_out_pos"] = [
            "middle",
            "end",
        ][int(time_ctrl_reg[7])]
        cfg_u["usr"]["sample_on_sync"] = str(bool(time_ctrl_reg[8]))
        cfg_u["usr"]["start_on_sync"] = str(bool(time_ctrl_reg[9]))
        cfg_u["PwrCtrlReg"] = lib._int2binarray(tmp[9], 16)
        cfg_u["A1"] = tmp[10]
        cfg_u["B0"] = tmp[11]
        cfg_u["B1"] = tmp[12]
        cfg_u["usr"]["compass_update_rate"] = tmp[13]
        cfg_u["coord_sys_axes"] = ["ENU", "XYZ", "beam"][tmp[14]]
        cfg_u["usr"]["n_bins"] = tmp[15]
        cfg_u["bin_length"] = tmp[16]
        cfg_u["burst_interval"] = tmp[17]
        cfg_u["usr"]["deployment_name"] = tmp[18].partition(b"\x00")[0].decode("utf-8")
        cfg_u["usr"]["wrap_mode"] = str(bool(tmp[19]))
        cfg_u["deployment_time"] = np.array(tmp[20:23])
        cfg_u["diagnotics_interval"] = tmp[23]
        mode = lib._int2binarray(tmp[24], 16)
        cfg_u["user_soundspeed_adj_factor"] = tmp[25]
        cfg_u["n_samples_diag"] = tmp[26]
        cfg_u["n_beams_cells_diag"] = tmp[27]
        cfg_u["n_pings_diag_wave"] = tmp[28]
        mode_test = lib._int2binarray(tmp[29], 16)
        cfg_u["usr"]["analog_in"] = tmp[30]
        sfw_ver = str(tmp[31])
        cfg_u["usr"]["software_version"] = (
            sfw_ver[0] + "." + sfw_ver[1:3] + "." + sfw_ver[3:]
        )
        cfg_u["usr"]["salinity"] = tmp[32] / 10
        cfg_u["VelAdjTable"] = np.array(tmp[33:123])
        cfg_u["usr"]["comments"] = tmp[123].partition(b"\x00")[0].decode("utf-8")
        cfg_u["waves"]["wave_processing_method"] = [
            "PUV",
            "SUV",
            "MLM",
            "MLMST",
            "None",
        ][tmp[124]]
        wave_meas_mode = lib._int2binarray(tmp[125], 16)
        cfg_u["waves"]["prc_dyn_wave_cell_pos"] = int(tmp[126] / 32767 * 100)
        cfg_u["waves"]["wave_transmit_pulse"] = tmp[127]
        cfg_u["waves"]["wave_blank_dist"] = tmp[128]
        cfg_u["waves"]["wave_cell_size"] = tmp[129]
        cfg_u["waves"]["n_samples_wave"] = tmp[130]
        cfg_u["adv"]["n_burst"] = tmp[131]
        cfg_u["analog_out_scale"] = tmp[132]
        cfg_u["corr_thresh"] = tmp[133]
        cfg_u["transmit_pulse_lag2"] = tmp[134]  # counts
        cfg_u["QualConst"] = np.array(tmp[135:143])
        self.f.seek(2, 1)  # checksum

        # Mode bits:
        cfg_u["usr"]["user_specified_sound_speed"] = str(mode[0])
        cfg_u["adp"]["wave_mode"] = ["Disabled", "Enabled"][int(mode[1])]
        cfg_u["usr"]["analog_output"] = str(mode[2])
        cfg_u["output_format"] = ["Vector", "ADV"][int(mode[3])]
        cfg_u["vel_scale_mm"] = [1, 0.1][int(mode[4])]
        cfg_u["usr"]["serial_output"] = str(mode[5])
        cfg_u["stage"] = str(mode[7])
        cfg_u["usr"]["power_output_analog"] = str(mode[8])
        cfg_u["mode_test_use_DSP"] = str(mode_test[0])
        cfg_u["mode_test_filter_output"] = ["total", "correction_only"][
            int(mode_test[1])
        ]
        cfg_u["waves"]["wave_fs"] = ["1 Hz", "2 Hz"][int(wave_meas_mode[0])]
        cfg_u["waves"]["wave_cell_position"] = ["fixed", "dynamic"][
            int(wave_meas_mode[1])
        ]
        cfg_u["waves"]["type_wave_cell_pos"] = [
            "pct_of_mean_pressure",
            "pct_of_min_re",
        ][int(wave_meas_mode[2])]

    def read_hdr_cfg(self):
        """Read header configuration block (0x04)"""
        # ID: '0x04' = 04
        cfg = self.config
        cfg["hdr"] = {}
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading header configuration (0x04) ping {self.c}"
            )
        # size is in # of words (1 word = 2 bytes)
        size = unpack(self.endian + "H", self.read(2))[0] * 2
        byts = self.read(size - 6)
        tmp = unpack(self.endian + "3H12s176s22sH", byts)
        head_config = lib._int2binarray(tmp[0], 16).astype(int)
        cfg["hdr"]["pressure_sensor"] = ["no", "yes"][head_config[0]]
        cfg["hdr"]["compass"] = ["no", "yes"][head_config[1]]
        cfg["hdr"]["tilt_sensor"] = ["no", "yes"][head_config[2]]
        cfg["hdr"]["orientation_down"] = int(head_config[2])
        cfg["hdr"]["carrier_freq_kHz"] = tmp[1]
        cfg["beam2inst_orientmat"] = (
            np.array(unpack(self.endian + "9h", tmp[4][8:26])).reshape(3, 3) / 4096.0
        )
        self.f.seek(2, 1)  # checksum

    def read_hdw_cfg(self):
        """Read hardware configuration block (0x05)"""
        # ID '0x05' = 05
        cfg_hw = self.config
        cfg_hw["hdw"] = {}
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading hardware configuration (0x05) ping {self.c}"
            )
        # size is in # of words (1 word = 2 bytes)
        size = unpack(self.endian + "H", self.read(2))[0] * 2
        byts = self.read(size - 6)

        tmp = unpack(self.endian + "14s6H12x4s", byts)
        cfg_hw["hdw"]["serial_number"] = tmp[0][:8].decode("utf-8")
        cfg_hw["ProLogID"] = unpack("B", tmp[0][8:9])[0]
        cfg_hw["hdw"]["ProLogFWver"] = tmp[0][10:].decode("utf-8")
        cfg_hw["board_config"] = tmp[1]
        cfg_hw["board_freq"] = tmp[2]
        cfg_hw["hdw"]["PIC_version"] = tmp[3]
        cfg_hw["hdw"]["hardware_rev"] = tmp[4]
        cfg_hw["hdw"]["recorder_size_bytes"] = tmp[5] * 65536
        status = lib._int2binarray(tmp[6], 16).astype(int)
        cfg_hw["hdw"]["vel_range"] = ["normal", "high"][status[0]]
        cfg_hw["hdw"]["firmware_version"] = tmp[7].decode("utf-8")
        self.f.seek(2, 1)  # checksum

    def read_aqd(self):
        """Read Aquadopp velocity block (0x01)"""
        # ID: '0x01' & '0x80' = 1 & 128
        c = self.c
        dat = self.data
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading Aquadopp (0x01) ping {self.c}"
            )
        if "temp" not in self.data["data_vars"]:
            self._init_data(defs.vec_data)
            self._dtypes += ["vec_data"]

        # size is in # of words (1 word = 2 bytes)
        size = unpack(self.endian + "H", self.read(2))[0] * 2
        byts = self.read(size - 6)
        dat["coords"]["time"][c] = lib.rd_time(byts[:6])
        ds = dat["sys"]
        dv = dat["data_vars"]
        (
            dv["error"][c],
            ds["AnaIn1"][c],
            dv["batt"][c],
            dv["c_sound"][c],
            dv["heading"][c],
            dv["pitch"][c],
            dv["roll"][c],
            p_msb,
            dv["status"][c],
            p_lsw,
            dv["temp"][c],
            dv["vel"][0, c],
            dv["vel"][1, c],
            dv["vel"][2, c],
            dv["amp"][0, c],
            dv["amp"][1, c],
            dv["amp"][2, c],
        ) = unpack(self.endian + "5H2h2BH4h3Bx", byts[6:])
        dv["pressure"][c] = 65536 * p_msb + p_lsw
        self.f.seek(2, 1)  # checksum
        self.c += 1

    def read_aqd_diag_hdr(self):
        """Read Aquadopp diagnostics header block (0x06)"""
        # ID: '0x06' = 6
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading Aquadopp diagnostics (0x06) ping {self.c}"
            )
        # size is in # of words (1 word = 2 bytes)
        size = unpack(self.endian + "H", self.read(2))[0] * 2
        byts = self.read(size - 6)
        tmp = unpack(self.endian + "2H4B8H6x", byts)
        hdrnow = {}
        hdrnow["n_records"] = tmp[0]
        hdrnow["cell_size_diag"] = tmp[1]
        hdrnow["noise1"] = tmp[2]
        hdrnow["noise2"] = tmp[3]
        hdrnow["noise3"] = tmp[4]
        hdrnow["noise4"] = tmp[5]
        hdrnow["proc_magn1"] = tmp[6]
        hdrnow["proc_magn2"] = tmp[7]
        hdrnow["proc_magn3"] = tmp[8]
        hdrnow["proc_magn4"] = tmp[9]
        hdrnow["distance1"] = tmp[10]
        hdrnow["distance2"] = tmp[11]
        hdrnow["distance3"] = tmp[12]
        hdrnow["distance4"] = tmp[13]
        self.f.seek(2, 1)  # checksum
        if "data_header" not in self.config:
            self.config["data_header"] = hdrnow
        else:
            if not isinstance(self.config["data_header"], list):
                self.config["data_header"] = [self.config["data_header"]]
            self.config["data_header"] += [hdrnow]

    def read_vec_check(self):
        """Read Vector probe check block (0x07)"""
        # ID: '0x07' = 07
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading Vector check data (0x07) ping {self.c}"
            )
        checknow = {}
        self.f.seek(2, 1)  # size
        tmp = unpack(self.endian + "2H", self.read(4))
        checknow["Samples"] = tmp[0]
        n = checknow["Samples"]
        checknow["First_samp"] = tmp[1]
        checknow["Amp1"] = tbx._nans(n, dtype=np.uint8) + 8
        checknow["Amp2"] = tbx._nans(n, dtype=np.uint8) + 8
        checknow["Amp3"] = tbx._nans(n, dtype=np.uint8) + 8
        byts = self.read(3 * n)
        tmp = unpack(self.endian + (3 * n * "B"), byts)
        for idx, nm in enumerate(["Amp1", "Amp2", "Amp3"]):
            checknow[nm] = np.array(tmp[idx * n : (idx + 1) * n], dtype=np.uint8)
        if "checkdata" not in self.config:
            self.config["checkdata"] = checknow
        else:
            if not isinstance(self.config["checkdata"], list):
                self.config["checkdata"] = [self.config["checkdata"]]
            self.config["checkdata"] += [checknow]
        self.f.seek(2, 1)  # checksum

    def read_vec(self):
        """Read Vector velocity block (0x10)"""
        # ID: '0x10' = 16
        c = self.c
        dat = self.data
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading Vector measurements (0x10) ping {self.c}"
            )
        if self.n_ensembles == c:
            raise IndexError("There are more ensembles in the file than expected.")

        if "vel" not in dat["data_vars"]:
            self._init_data(defs.vec_data)
            self._dtypes += ["vec_data"]

        # There isn't a size byte in vector velocity packet
        byts = self.read(20)
        ds = dat["sys"]
        dv = dat["data_vars"]
        (
            a2_lsw,
            ds["Count"][c],
            p_msb,
            a2_msb,
            p_lsw,
            ds["AnaIn1"][c],
            dv["vel"][0, c],
            dv["vel"][1, c],
            dv["vel"][2, c],
            dv["amp"][0, c],
            dv["amp"][1, c],
            dv["amp"][2, c],
            dv["corr"][0, c],
            dv["corr"][1, c],
            dv["corr"][2, c],
        ) = unpack(self.endian + "4B2H3h6B", byts)
        ds["AnaIn2"] = 65536 * a2_msb + a2_lsw
        dv["pressure"][c] = 65536 * p_msb + p_lsw
        self.f.seek(2, 1)  # checksum
        self.c += 1

    def read_vec_sys(self):
        """Read Vector system data block (0x11)"""
        # ID: '0x11' = 17
        c = self.c
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading Vector system data (0x11) ping {self.c}"
            )
        dat = self.data
        if self._lastread[:2] == [
            "vec_checkdata",
            "vec_hdr",
        ]:
            self.burst_start[c] = True
        if "time" not in dat["coords"]:
            self._init_data(defs.vec_sys)
            self._dtypes += ["vec_sys"]

        self.f.seek(2, 1)  # size
        timestamp = lib.rd_time(self.read(6))
        dat["coords"]["time"][c] = timestamp
        dat["coords"]["time_sys"][c] = timestamp
        ds = dat["sys"]
        dv = dat["data_vars"]
        (
            dv["batt"][c],
            dv["c_sound"][c],
            dv["heading"][c],
            dv["pitch"][c],
            dv["roll"][c],
            dv["temp"][c],
            dv["error"][c],
            dv["status"][c],
            ds["AnaIn"][c],
        ) = unpack(self.endian + "3H3h2BH", self.read(16))
        self.f.seek(2, 1)  # checksum

    def read_vec_hdr(self):
        """Read Vector header block (0x12)"""
        # ID: '0x12' = 18
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading Vector header data (0x12) ping {self.c}"
            )
        hdrnow = {}
        # size is in # of words (1 word = 2 bytes)
        size = unpack(self.endian + "H", self.read(2))[0] * 2
        byts = self.read(size - 6)
        hdrnow["time"] = lib.rd_time(byts[:6])
        tmp = unpack(self.endian + "H3Bx3B21x", byts[6:36])
        hdrnow["n_records"] = tmp[0]
        hdrnow["noise1"] = tmp[1]
        hdrnow["noise2"] = tmp[2]
        hdrnow["noise3"] = tmp[3]
        hdrnow["corr1"] = tmp[4]
        hdrnow["corr2"] = tmp[5]
        hdrnow["corr3"] = tmp[6]
        self.f.seek(2, 1)  # checksum

        if "data_header" not in self.config:
            self.config["data_header"] = hdrnow
        else:
            if not isinstance(self.config["data_header"], list):
                self.config["data_header"] = [self.config["data_header"]]
            self.config["data_header"] += [hdrnow]

    def read_profile(self, skip_bytes=0):
        """Reads AWAC or Aquadopp profile data"""
        dat = self.data
        nbins = self.config["usr"]["n_bins"]
        n = self.config["usr"]["n_beams"]
        self.f.seek(2, 1)  # size
        init_bytes = 26 + skip_bytes
        # There is a fill byte if the number of bins is odd
        fill_byte = 1 if (nbins % 2) else 0
        byts = self.read(init_bytes + n * 3 * nbins + fill_byte)
        c = self.c
        dat["coords"]["time"][c] = lib.rd_time(byts[:6])
        ds = dat["sys"]
        dv = dat["data_vars"]
        (
            dv["error"][c],
            ds["AnaIn1"][c],
            dv["batt"][c],
            dv["c_sound"][c],
            dv["heading"][c],
            dv["pitch"][c],
            dv["roll"][c],
            p_msb,
            dv["status"][c],
            p_lsw,
            dv["temp"][c],
        ) = unpack(self.endian + "5H2h2BHh", byts[6:26])
        dv["pressure"][c] = 65536 * p_msb + p_lsw

        tmp = unpack(
            self.endian + str(n * nbins) + "h" + str(n * nbins) + "B",
            byts[init_bytes : init_bytes + n * 3 * nbins],  # 3 b/c 3 bytes per row
        )
        for idx in range(n):
            dv["vel"][idx, :, c] = tmp[idx * nbins : (idx + 1) * nbins]
            dv["amp"][idx, :, c] = tmp[(idx + n) * nbins : (idx + n + 1) * nbins]

        self.f.seek(2, 1)  # checksum
        self.c += 1

    def read_awac_profile(self):
        """Read AWAC profile measurements block (0x20)"""
        # ID: '0x20' = 32
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading AWAC velocity data (0x20) ping {self.c}"
            )
        if "temp" not in self.data["data_vars"]:
            self._init_data(defs.awac_profile)
            self._dtypes += ["awac_profile"]

        # The nortek system integrator manual specifies an 88 byte 'spare'
        # field, therefore we start at 116.
        self.read_profile(skip_bytes=88)

    def read_aqd_profile(self):
        """Read Aquadopp profile measurements block (0x21)"""
        # ID: '0x21' = 33
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading Aquadopp velocity data (0x21) ping {self.c}"
            )
        if "temp" not in self.data["data_vars"]:
            self._init_data(defs.awac_profile)
            self._dtypes += ["awac_profile"]

        self.read_profile(skip_bytes=0)

    def read_aqd_profile_hr(self):
        """Read high resolution Aquadopp profile measurements block (0x2a)"""
        # ID: '0x2a' = 42
        dat = self.data
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading Aquadopp velocity data (0x2a) ping {self.c}"
            )
        if "temp" not in dat["data_vars"]:
            self._init_data(defs.aqd_hr_profile)
            self._dtypes += ["awac_profile"]
            self.data["attrs"]["hr_profile"] = 1

        self.f.seek(2, 1)  # size
        byts = self.read(50)
        c = self.c
        dat["coords"]["time"][c] = lib.rd_time(byts[:6])
        ds = dat["sys"]
        dv = dat["data_vars"]
        (
            milliseconds,
            dv["error"][c],
            dv["batt"][c],
            dv["c_sound"][c],
            dv["heading"][c],
            dv["pitch"][c],
            dv["roll"][c],
            p_msb,
            dv["status"][c],
            p_lsw,
            dv["temp"][c],
            ds["AnaIn1"][c],
            ds["AnaIn2"][c],
            nbeams,
            ncells,
        ) = unpack(self.endian + "5H2h2BHh2H2B", byts[6:32])
        dat["coords"]["time"][c] += milliseconds / 1000
        dv["pressure"][c] = 65536 * p_msb + p_lsw

        hr_bytes = self.read(nbeams * ncells * 4)
        tmp = unpack(
            self.endian + str(nbeams * ncells) + "h" + str(2 * nbeams * ncells) + "B",
            hr_bytes,
        )
        for idx in range(nbeams):
            dv["vel"][idx, :, c] = tmp[idx * ncells : (idx + 1) * ncells]
            dv["amp"][idx, :, c] = tmp[
                (idx + nbeams) * ncells : (idx + nbeams + 1) * ncells
            ]
            dv["corr"][idx, :, c] = tmp[
                (idx + 2 * nbeams) * ncells : (idx + 2 * nbeams + 1) * ncells
            ]
        self.f.seek(2, 1)  # checksum
        self.c += 1

    def read_awac_waves(self):
        """Read AWAC wave (0x30) and SUV (0x36) data blocks"""
        # IDs: '0x30' & '0x36'  == 48 & 54
        c = self.c
        dat = self.data
        nbeams = self.config["usr"]["n_beams"]
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading AWAC wave data (0x30) ping {self.c}"
            )
        if "dist1" not in dat["data_vars"]:
            self._init_data(defs.wave_data)
            self._dtypes += ["wave_data"]

        # size is in # of words (1 word = 2 bytes)
        size = unpack(self.endian + "H", self.read(2))[0] * 2
        byts = self.read(size - 6)
        tmp = unpack(self.endian + "h2H4h4B", byts)
        ds = dat["sys"]
        dv = dat["data_vars"]
        dv["pressure"][c] = tmp[0]  # (0.001 dbar)
        dv["dist1"][c] = tmp[1]  # distance 1 to surface, vertical beam (mm)
        ds["AnaIn1"][c] = tmp[2]  # analog input 1
        dv["vel"][0, c] = tmp[3]  # velocity beam 1 (mm/s) (East for SUV)
        dv["vel"][1, c] = tmp[4]  # velocity beam 2 (mm/s) (North for SUV)
        dv["vel"][2, c] = tmp[5]  # velocity beam 3 (mm/s) (Up for SUV)
        if nbeams == 4:
            dv["vel"][3, c] = tmp[6]  # velocity beam 4 (mm/s) (non-AST AWACs)
        else:
            dv["dist2"][c] = tmp[6]  # distance 2 to surface, vertical beam (mm)
        dv["amp"][0, c] = tmp[7]  # amplitude beam 1 (counts)
        dv["amp"][1, c] = tmp[8]  # amplitude beam 2 (counts)
        dv["amp"][2, c] = tmp[9]  # amplitude beam 3 (counts)
        if nbeams == 4:
            dv["amp"][3, c] = tmp[10]  # amplitude beam 4 (counts) (non-AST AWACs)
        else:
            dv["quality"][c] = tmp[10]  # AST quality (counts)
        self.f.seek(2, 1)  # checksum
        self.c += 1

    def read_awac_waves_hdr(self):
        """Read AWAC header bock for wave data (0x31)"""
        # ID: '0x31' == 49
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading AWAC header data (0x31) ping {self.c}"
            )
        hdrnow = {}
        # size is in # of words (1 word = 2 bytes)
        size = unpack(self.endian + "H", self.read(2))[0] * 2
        byts = self.read(size - 6)
        hdrnow["time"] = lib.rd_time(byts[:6])
        tmp = unpack(self.endian + "5H2h2HhH4B4H14x", byts[6:54])
        hdrnow["n_records"] = tmp[0]
        hdrnow["blank_dist"] = tmp[1]  # counts
        hdrnow["batt"] = tmp[2]  # voltage (0.1 V)
        hdrnow["c_sound"] = tmp[3]  # c (0.1 m/s)
        hdrnow["heading"] = tmp[4]  # (0.1 deg)
        hdrnow["pitch"] = tmp[5]  # (0.1 deg)
        hdrnow["roll"] = tmp[6]  # (0.1 deg)
        hdrnow["pressure1"] = tmp[7]  # min pressure previous profile (0.001 dbar)
        hdrnow["pressure2"] = tmp[8]  # max pressure previous profile (0.001 dbar)
        hdrnow["temp"] = tmp[9]  # (0.01 deg C)
        hdrnow["cell_size"] = tmp[10]  # (counts of T3)
        hdrnow["noise1"] = tmp[11]
        hdrnow["noise2"] = tmp[12]
        hdrnow["noise3"] = tmp[13]
        hdrnow["noise4"] = tmp[14]
        hdrnow["proc_magn1"] = tmp[15]
        hdrnow["proc_magn2"] = tmp[16]
        hdrnow["proc_magn3"] = tmp[17]
        hdrnow["proc_magn4"] = tmp[18]
        self.f.seek(2, 1)  # checksum
        if "data_header" not in self.config:
            self.config["data_header"] = hdrnow
        else:
            if not isinstance(self.config["data_header"], list):
                self.config["data_header"] = [self.config["data_header"]]
            self.config["data_header"] += [hdrnow]
        self.f.seek(2, 1)  # checksum

    def read_awac_stage(self):
        """Read AWAC altimeter (0x42) data block"""
        # IDs: '0x42'  == 66
        c = self.c
        dat = self.data
        nbins = self.config["usr"]["n_bins"]
        nbeams = self.config["usr"]["n_beams"]
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading wave data (0x42) ping {self.c}"
            )
        if "ast_dist1" not in dat["data_vars"]:
            self._init_data(defs.stage_data)
            self._dtypes += ["stage_data"]

        self.f.seek(2, 1)  # size
        byts = self.read(28)
        dv = dat["data_vars"]
        (
            dv["amp_alt"][0, c],  # amplitude beam 1 (counts)
            dv["amp_alt"][1, c],  # amplitude beam 2 (counts)
            dv["amp_alt"][2, c],  # amplitude beam 3 (counts)
            dv["pressure"][c],  # (0.001 dbar)
            dv["ast_dist1"][c],  # altimeter range estimate (1 mm) using AST
            dv["ast_quality"][c],  # alimeter quality for AST algorithm
            dv["c_sound"][c],  # speed of sound (0.1 m/s)
            dv["ast_dist2"][c],  # altimeter range estimate (1 mm) using AST
            dv["vel_alt"][0, c],  # velocity beam 1 (mm/s) East for SUV
            dv["vel_alt"][1, c],  # North for SUV
            dv["vel_alt"][2, c],  # Up for SUV
        ) = unpack(self.endian + "2x3B2x2hH2h2x3h3x", byts)
        alt_bytes = self.read(nbeams * nbins)
        tmp = unpack(
            self.endian + str(nbeams * nbins) + "B",
            alt_bytes,
        )
        for idx in range(nbeams):
            dv["amp"][idx, :, c] = tmp[idx * nbins : (idx + 1) * nbins]

        # There is a fill byte if the number of bins is odd
        fill_byte = 1 if (nbins % 2) else 0
        self.f.seek(fill_byte + 2, 1)  # checksum
        self.c += 1

    def read_imu(self):
        """Read ADV inertial measurement unit (IMU) data block (0x71)"""

        # ID: '0x71' = 113
        def update_defs(dat, mag=False, orientmat=False):
            imu_data = {
                "accel": ["m s-2", "Acceleration"],
                "angrt": ["rad s-1", "Angular Velocity"],
                "mag": ["gauss", "Compass"],
                "orientmat": ["1", "Orientation Matrix"],
            }
            for ky in imu_data:
                dat["units"].update({ky: imu_data[ky][0]})
                dat["long_name"].update({ky: imu_data[ky][1]})
            if not mag:
                dat["units"].pop("mag")
                dat["long_name"].pop("mag")
            if not orientmat:
                dat["units"].pop("orientmat")
                dat["long_name"].pop("orientmat")

        # 0x71 = 113
        if self.c == 0:
            logging.warning(
                'First "IMU data" block ' 'is before first "vector system data" block.'
            )
        else:
            self.c -= 1
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading Vector IMU data (0x71) ping {self.c}"
            )

        # size is in # of words (1 word = 2 bytes)
        size = unpack(self.endian + "H", self.read(2))[0] * 2
        # first is count, 2nd is the id
        ahrsid = unpack(self.endian + "xB", self.read(2))[0]
        if hasattr(self, "_ahrsid") and self._ahrsid != ahrsid:
            logging.warning("AHRS_ID changes mid-file!")

        if ahrsid in [195, 204, 210, 211]:
            self._ahrsid = ahrsid

        c = self.c
        dat = self.data
        dv = dat["data_vars"]
        da = dat["attrs"]
        da["has_imu"] = 1  # logical
        if "accel" not in dv:
            self._dtypes += ["imu"]
            if ahrsid == 195:
                self._orient_dnames = ["accel", "angrt", "orientmat"]
                dv["accel"] = tbx._nans((3, self.n_ensembles), dtype=np.float32)
                dv["angrt"] = tbx._nans((3, self.n_ensembles), dtype=np.float32)
                dv["orientmat"] = tbx._nans((3, 3, self.n_ensembles), dtype=np.float32)
                rv = ["accel", "angrt"]
                if not all(x in da["rotate_vars"] for x in rv):
                    da["rotate_vars"].extend(rv)
                update_defs(dat, mag=False, orientmat=True)

            if ahrsid in [204, 210]:
                self._orient_dnames = ["accel", "angrt", "mag", "orientmat"]
                dv["accel"] = tbx._nans((3, self.n_ensembles), dtype=np.float32)
                dv["angrt"] = tbx._nans((3, self.n_ensembles), dtype=np.float32)
                dv["mag"] = tbx._nans((3, self.n_ensembles), dtype=np.float32)
                rv = ["accel", "angrt", "mag"]
                if not all(x in da["rotate_vars"] for x in rv):
                    da["rotate_vars"].extend(rv)
                if ahrsid == 204:
                    dv["orientmat"] = tbx._nans(
                        (3, 3, self.n_ensembles), dtype=np.float32
                    )
                update_defs(dat, mag=True, orientmat=True)

            if ahrsid == 211:
                self._orient_dnames = ["angrt", "accel", "mag"]
                dv["angrt"] = tbx._nans((3, self.n_ensembles), dtype=np.float32)
                dv["accel"] = tbx._nans((3, self.n_ensembles), dtype=np.float32)
                dv["mag"] = tbx._nans((3, self.n_ensembles), dtype=np.float32)
                rv = ["angrt", "accel", "mag"]
                if not all(x in da["rotate_vars"] for x in rv):
                    da["rotate_vars"].extend(rv)
                update_defs(dat, mag=True, orientmat=False)

        if ahrsid == 195:  # 0xc3
            byts = self.read(size - 8)
            dt = unpack(self.endian + "6f9f4x", byts)
            dv["angrt"][:, c], dv["accel"][:, c] = (
                dt[0:3],
                dt[3:6],
            )
            dv["orientmat"][:, :, c] = (dt[6:9], dt[9:12], dt[12:15])
        elif ahrsid == 204:  # 0xcc
            byts = self.read(size - 8)
            dt = unpack(self.endian + "18f6x", byts)
            dv["accel"][:, c], dv["angrt"][:, c], dv["mag"][:, c] = (
                dt[0:3],
                dt[3:6],
                dt[6:9],
            )
            dv["orientmat"][:, :, c] = (dt[9:12], dt[12:15], dt[15:18])
        elif ahrsid == 211:
            byts = self.read(size - 8)
            dt = unpack(self.endian + "9f6x", byts)
            dv["angrt"][:, c], dv["accel"][:, c], dv["mag"][:, c] = (
                dt[0:3],
                dt[3:6],
                dt[6:9],
            )
        else:
            logging.warning("Unrecognized IMU identifier: " + str(ahrsid))
            self.f.seek(-2, 1)
            return 10

        self.f.seek(2, 1)  # checksum
        self.c += 1  # reset the increment

    def read_aqd_mag(self):
        """Read Aquadopp velocity and magnetometer block (0x81)"""
        # ID: '0x81' = 129
        c = self.c
        dat = self.data
        if self.debug:
            logging.info(
                f"Position: {self.pos} - Reading Aquadopp (0x81) ping {self.c}"
            )
        if "temp" not in self.data["data_vars"]:
            self._init_data(defs.vec_data)
            self._init_data(defs.vec_sys)
            self._dtypes += ["vec_data", "vec_sys"]

        # size is in # of words (1 word = 2 bytes)
        size = unpack(self.endian + "H", self.read(2))[0] * 2
        byts = self.read(size - 6)
        dat["coords"]["time"][c] = lib.rd_time(byts[:6])
        ds = dat["sys"]
        dv = dat["data_vars"]
        (
            dv["error"][c],
            ds["AnaIn1"][c],
            dv["batt"][c],
            ds["AnaIn2"][c],
            dv["heading"][c],
            dv["pitch"][c],
            dv["roll"][c],
            p_msb,
            dv["status"][c],
            p_lsw,
            dv["temp"][c],
            dv["c_sound"][c],
            dv["ensemble"][c],
            dv["mag"][0, c],
            dv["mag"][1, c],
            dv["mag"][2, c],
            dv["vel"][0, c],
            dv["vel"][1, c],
            dv["vel"][2, c],
            dv["amp"][0, c],
            dv["amp"][1, c],
            dv["amp"][2, c],
        ) = unpack(self.endian + "5H2h2BHhH7h3Bx", byts[6:46])
        dv["pressure"][c] = 65536 * p_msb + p_lsw
        self.f.seek(2, 1)  # checksum
        self.c += 1

    def cleanup(self):
        """Convert and scale raw measurements to physical quantities."""
        for nm in self._dtypes:
            getattr(self, "convert_" + nm)()
        for nm in ["data_header", "checkdata"]:
            if nm in self.config and isinstance(self.config[nm], list):
                self.config[nm] = lib._recatenate(self.config[nm])

    def _convert_data(self, vardict):
        """
        Convert the data to scientific units according to 'vardict'.

        Parameters
        ----------
        vardict : (dict of :class:`<VarAttrs>`)
            The variable definitions in the :class:`<VarAttrs>` specify
            how to scale each data variable.
        """
        for nm, vd in list(vardict.items()):
            if vd.group is None:
                dat = self.data
            else:
                dat = self.data[vd.group]
            retval = vd.scale(dat[nm])
            # This checks whether a new data object was created:
            # 'scale' returns None if it modifies the existing data.
            if retval is not None:
                dat[nm] = retval

    def convert_vec_sys(self):
        """Convert raw Vector system data into physical quantities."""
        dat = self.data
        fs = dat["attrs"]["fs"]
        self._convert_data(defs.vec_sys)
        time = dat["coords"]["time"]
        dv = dat["data_vars"]
        dc = dat["coords"]
        dat["sys"]["_sysi"] = ~np.isnan(time)
        # Timestamps are recorded in the vector system block,
        # not the velocity block. Therefore we must interpolate
        # what the velocity timestamps are based on the number
        # of pings per burst (time is saved in-place here)
        nburst = self.config["adv"]["n_burst"]
        if nburst == 0:
            num_bursts = 1
            nburst = len(time)
        else:
            num_bursts = int(len(time) // nburst + 1)
        for nb in range(num_bursts):
            iburst = slice(nb * nburst, (nb + 1) * nburst)
            sysi = dat["sys"]["_sysi"][iburst]
            if len(sysi) == 0:
                break
            # Skip the first entry for the interpolation process
            inds = np.nonzero(sysi)[0][1:]
            arng = np.arange(len(time[iburst]), dtype=np.float64)
            if len(inds) >= 2:
                p = np.poly1d(np.polyfit(inds, time[iburst][inds], 1))
                time[iburst] = p(arng)
            elif len(inds) == 1:
                time[iburst] = (arng - inds[0]) / (fs * 3600 * 24) + time[iburst][
                    inds[0]
                ]
            else:
                time[iburst] = time[iburst][0] + arng / (fs * 24 * 3600)

        # If the orientation matrix is saved in the dataset, then we
        # don't need to interpolate heading, pitch, and roll.
        to_ignore = []
        if "orientmat" not in dv:
            tbx.interpgaps(dv["heading"], time)
            tbx.interpgaps(dv["pitch"], time)
            tbx.interpgaps(dv["roll"], time)
            to_ignore = ["heading", "pitch", "roll"]

        # Drop nan's from system variables
        mask = np.isnan(dc["time_sys"])
        for var in defs.vec_sys.keys():
            if (var not in dv) or (var in to_ignore):
                continue
            dv[var] = dv[var][~mask]
        dc["time_sys"] = dc["time_sys"][~mask]

    def convert_vec_data(self):
        """Convert raw Vector measurements to physical quantities."""
        self._convert_data(defs.vec_data)
        dat = self.data
        # Apply velocity scaling (1 or 0.1)
        dat["data_vars"]["vel"] *= self.config["vel_scale_mm"]

    def convert_awac_profile(self):
        """Convert raw AWAC and Aquadopp profile measurements to physical quantities."""
        self._convert_data(defs.awac_profile)
        # Calculate the ranges. (Manually calculated)
        if "hr_profile" in self.data["attrs"]:
            cs_coeff = {2000: 0.00675, 1000: 0.01350}
            bd_coeff = {2000: 0.00662, 1000: 0.00673}
        else:
            cs_coeff = {2000: 0.0239, 1000: 0.0478, 600: 0.0797, 400: 0.1195}
            bd_coeff = {2000: 0.02228, 1000: 0.02266, 600: 0.02281, 400: 0.02289}
        # Head angle is 25 degrees for all awacs.
        h_ang = 25 * (np.pi / 180)
        # Cell size
        cs = round(
            self.config["bin_length"]
            / 256
            * cs_coeff[self.config["hdr"]["carrier_freq_kHz"]]
            * np.cos(h_ang),
            ndigits=2,
        )
        # Blanking distance
        bd = round(
            self.config["blank_dist"]
            * bd_coeff[self.config["hdr"]["carrier_freq_kHz"]]
            * np.cos(h_ang)
            - cs,
            ndigits=2,
        )
        r = (np.float32(np.arange(self.config["usr"]["n_bins"])) + 1) * cs + bd
        self.data["coords"]["range"] = r
        self.data["attrs"]["cell_size"] = float(cs)
        self.data["attrs"]["blank_dist"] = float(bd)

    def convert_imu(self):
        """Rotate IMU data into ADV coordinate system."""
        dv = self.data["data_vars"]
        for nm in self._orient_dnames:
            # Rotate the MS orientation data (in MS 3DM-GX3 coordinate system)
            # to be consistent with the ADV coordinate system.
            # (x,y,-z)_ms = (z,y,x)_adv
            dv[nm][2], dv[nm][0] = (dv[nm][0], -dv[nm][2].copy())
        if "orientmat" in self._orient_dnames:
            # MS coordinate system is in North-East-Down (NED),
            # we want East-North-Up (ENU)
            dv["orientmat"][:, 2] *= -1
            dv["orientmat"][:, 0], dv["orientmat"][:, 1] = (
                dv["orientmat"][:, 1],
                dv["orientmat"][:, 0].copy(),
            )
        if "accel" in dv:
            # This value comes from the MS 3DM-GX3 MIP manual
            dv["accel"] *= 9.80665
        if self._ahrsid in [195, 211]:
            # These are DAng and DVel, so we convert them to angrt, accel here
            dv["angrt"] *= self.config["fs"]
            dv["accel"] *= self.config["fs"]
