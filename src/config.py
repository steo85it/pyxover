# Options configuration for pyxover applications
import datetime as dt
import json
import multiprocessing as mp
import os
import pickle

import numpy as np
import pandas as pd
from xovutil.units import deg2as

class XovOpt:

    __conf = {
        # env opt
        "debug": False,
        "local": False, #
        "parallel": False,
        "partials": True,
        "unittest": False,

        "body" : 'MERCURY', #
        "instrument" : "MLA", #"pawstel", #"BELA", #
        "selected_hemisphere" : 'N',

        # dirs
        "basedir": 'pawstel/data/',
        "rawdir": f'raw/',
        "outdir": f'out/',
        "auxdir": f'aux/',
        "tmpdir": f'tmp/',
        "inpdir": f'',
        "spauxdir": 'KX_spk/',  # 'AG_AC_spk/' #'KX_spk/' #'OD380_spk/' #'AG_spk/'

        # pyxover options
        # set number of processors to use
        "n_proc": mp.cpu_count() - 3,
        "import_proj": False,
        "import_abmat": "",

        # processing opt
        "expopt" : 'BS0',
        "resopt" : [0],
        "amplopt" : [1],

        "parOrb": {'dA': 20., 'dC': 20., 'dR': 5.},  # ,'dRl':0.2, 'dPt':0.2} #
        "parGlo": {'dRA': [0.2, 0.000, 0.000], 'dDEC': [0.36, 0.000, 0.000], 'dPM': [0, 0.013, 0.000],
              'dL': 1.e-3 * deg2as(1.) * np.linalg.norm([0.00993822, -0.00104581, -0.00010280, -0.00002364, -0.00000532]), 'dh2': 0.1},

        # parameter constraints for solution
        "par_constr": {'dR/dRA': 1.e2, 'dR/dDEC': 1.e2, 'dR/dL': 1.e2, 'dR/dPM': 1.e2, 'dR/dh2': 3.e-1, 'dR/dA': 1.e2,
                  'dR/dC': 1.e2, 'dR/dR': 2.e1},  # , 'dR/dRl':5.e1, 'dR/dPt':5.e1} #
        # 'dR/dA1':1.e-1, 'dR/dC1':1.e-1,'dR/dR1':1.e-1, 'dR/dA2':1.e-2, 'dR/dC2':1.e-2,'dR/dR2':1.e-2} #, 'dR/dA2':1.e-4, 'dR/dC2':1.e-4,'dR/dR2':1.e-2} # 'dR/dA':100., 'dR/dC':100.,'dR/dR':100.} #, 'dR/dh2': 1} #
        "mean_constr": {'dR/dA': 1.e0, 'dR/dC': 1.e0, 'dR/dR': 1.e0},  # , 'dR/dRl':1.e-1, 'dR/dPt':1.e-1}
        # define if it's a closed loop simulation run
        "cloop_sim": False,

        # perturbations for closed loop sims (dRl, dPt, dRA, dDEC, dL in arcsec; dPM in arcsec/Julian year)
        "pert_cloop_orb": {},  # 'dA':50., 'dC':50., 'dR':20.,'dRl':0.5, 'dPt':0.5} #} #, 'dA1':20., 'dC1':20., 'dR1':5.
        # in deg and deg/day as reminder pert_cloop_glo": {'dRA':[0.0015deg, 0.000, 0.000], 'dDEC':[0.0015deg, 0.000, 0.000],'dPM':[0, 2.e-6deg/day, 0.000],'dL':~3*1.5as, 'dh2':-1.} # compatible with current uncertitudes
        "pert_cloop_glo": {},  # 'dRA':[3.*5., 0.000, 0.000], 'dDEC':[3.*5., 0.000, 0.000],'dPM':[0, 3.*3., 0.000],'dL':3.*deg2as(1.5*0.03)*np.linalg.norm([0.00993822,-0.00104581,-0.00010280,-0.00002364,-0.00000532]), 'dh2':-1.} #
        "pert_cloop": {}, # initialized by check_consistency below
        # perturb individual tracks
        "pert_tracks": [],  # '1107021838','1210192326','1403281002','1503191143'] #

        # select subset of parameters to solve for
        "sol4_orb": [None],  # '1503250029'] #'1107021838','1210192326','1403281002','1503191143']  #
        "sol4_orbpar": [None],  # ['dA','dC','dR'] #,'dRl','dPt'] #,'dA1','dC1','dR1','dA2','dC2','dR2']  #] #
        "sol4_glo": ['dR/dRA', 'dR/dDEC', 'dR/dPM', 'dR/dL'],  # ,'dR/dh2'] #,  None]

        # orbital representation
        "OrbRep": 'cnt' , # 'lin' # 'quad' #

        # interpolation/spice direct call (0: use spice, 1: yes, use interpolation, 2: yes, create interpolation)
        "SpInterp": 0,
        "spice_meta": 'mymeta',
        "spice_spk": [], # list of additional kernels to load
        # create new gtrack (0:no, 1:yes, if not already present, 2: yes, create and replace)
        "new_gtrack": 2,
        # create new xov (0:no, 1:yes, if not already present, 2: yes, create and replace)
        "new_xov": 2,

        # Other options
        "weekly_sets": False,
        # monthly or yearly sets for PyXover
        "monthly_sets": False,
        # analyze multi-xov pairs
        "multi_xov": False,
        # compute full covariance (could give memory issues)
        "full_covar": False,  # True #
        # roughness map
        "roughn_map": False,
        # new algo
        "new_algo": True,  # False #
        # load input xov
        "compute_input_xov": True,
        # Measurement sampling
        "msrm_sampl" : 2, # 4, 6, 8, 10 ...
        # number of la points around xovers (on both sides) for interpolation
        "n_interp" : 6,

        # PyAltSim options
        # simulation mode ! WD: possible option to (0:no, 1:yes, use, 2: yes, create)
        "sim_altdata": 0,
        # recompute a priori
        "new_illumNG": 0,
        # interpolation/spice direct call (0:no, 1:yes, use, 2: yes, create)
        "new_sim" : 2,
        # use large scale topography
        "apply_topo": 0,
        # apply small scale topography (simulated)
        "small_scale_topo": False,
        # range noise
        "range_noise": 0,
        # range noise mean and std [m]
        "range_noise_mean_std" : [0.,0.],
        # local/global DEM (LOLA)
        "local_dem": True,
        # Maximum range altitude [km]
        "max_range_altitude": 1050,
        # Laser altimeter sampling rate [Hz]
        "sampling_rate": 10,

        # vecopts
        # Setup some useful options
        "vecopts": {'SCID': '-236',
                   'SCNAME': 'MESSENGER',
                   'SCFRAME': -236000,
                   'INSTID': (-236500, -236501),
                   'INSTNAME': ('MSGR_MLA', 'MSGR_MLA_RECEIVER'),
                   'PLANETID': '199',
                   'PLANETNAME': 'MERCURY',
                   'PLANETRADIUS': 2440.,
                   'PLANETFRAME': 'IAU_MERCURY',
                   'OUTPUTTYPE': 1,
                   'ALTIM_BORESIGHT': '',
                   'INERTIALFRAME': 'J2000',
                   'INERTIALCENTER': 'SSB',
                   'PM_ORIGIN': 'J2013.0',
                   'PARTDER': ''}
    }
    __setters = list(__conf.keys())

    __descriptions = {
        "debug": "Enable verbose debug output and extra diagnostic columns",
        "local": "Run locally (e.g., interactive progress bars vs cluster/SLURM)",
        "parallel": "Enable multiprocessing parallel execution",
        "partials": "Compute and use partial derivatives with respect to solve-for parameters",
        "unittest": "Enable unit-test mode (limits simulated time span in PyAltSim)",
        "body": "Target planetary body name (must match vecopts['PLANETNAME'])",
        "instrument": "Laser altimeter instrument name (e.g., MLA, BELA, CALA, LOLA, pawstel)",
        "selected_hemisphere": "Hemisphere filter for observation selection ('N' or 'S')",
        "basedir": "Base directory for raw, out, aux, and tmp subdirectories",
        "rawdir": "Directory containing raw or simulated altimetry RDR files",
        "outdir": "Directory where processed outputs and option logs are written",
        "auxdir": "Directory containing auxiliary files (SPICE kernels, DEMs)",
        "tmpdir": "Directory for temporary intermediate files",
        "inpdir": "Input path prefix (used in LOLA workflows)",
        "spauxdir": "Subdirectory under auxdir for pre-interpolated SPICE auxiliary files",
        "n_proc": "Number of CPU processes to use in parallel sections",
        "import_proj": "Import previously projected ground-track data instead of recomputing",
        "import_abmat": "Tuple (enabled, path_glob) to import an existing Abmat solution",
        "expopt": "Experiment identifier string",
        "resopt": "Topography/simulation resolution parameter",
        "amplopt": "Topography/simulation amplitude parameter",
        "parOrb": "A priori uncertainties/scales for orbital parameters (dA, dC, dR, etc.)",
        "parGlo": "A priori uncertainties/scales for global geodetic parameters (dRA, dDEC, dPM, dL, dh2)",
        "par_constr": "A priori parameter constraints for least-squares inversion",
        "mean_constr": "Mean orbital constraint weights across tracks",
        "cloop_sim": "Enable closed-loop simulation mode with synthetic perturbations",
        "pert_cloop_orb": "Closed-loop orbital parameter perturbations",
        "pert_cloop_glo": "Closed-loop global parameter perturbations",
        "pert_cloop": "Combined closed-loop perturbations ({'orb': ..., 'glo': ...})",
        "pert_tracks": "List of track IDs to perturb individually",
        "sol4_orb": "List of orbit IDs to solve for",
        "sol4_orbpar": "List of orbital parameters to solve for (e.g., ['dA', 'dC', 'dR'])",
        "sol4_glo": "List of global geodetic parameters to solve for",
        "OrbRep": "Orbital correction representation ('cnt', 'lin', 'quad', 'per')",
        "SpInterp": "SPICE mode (0: direct SPICE, 1: use interpolation, 2: create interpolation, 3: preload only)",
        "spice_meta": "SPICE metakernel filename inside auxdir",
        "spice_spk": "List of additional SPICE kernel paths to load",
        "new_gtrack": "Ground-track creation mode (0: no, 1: if absent, 2: create and replace)",
        "new_xov": "Crossover creation mode (0: no, 1: if absent, 2: create and replace)",
        "weekly_sets": "Group PyXover datasets into weekly sets",
        "monthly_sets": "Group PyXover datasets into monthly (vs yearly) sets",
        "multi_xov": "Analyze multi-crossover pairs",
        "full_covar": "Compute full covariance matrix",
        "roughn_map": "Enable roughness map computation",
        "new_algo": "Use fine crossover search algorithm (xov_prc_iters_run)",
        "compute_input_xov": "Compute rough input crossovers at iteration 0",
        "msrm_sampl": "Measurement downsampling step for rough crossover search (even int)",
        "n_interp": "Number of altimetry points around crossovers for fine interpolation",
        "sim_altdata": "PyAltSim simulation mode (0/False: off, 1: use, 2/True: create)",
        "new_illumNG": "Recompute a priori ground illumination/epoch predictions",
        "new_sim": "Simulation SPICE interpolation mode (0: no, 1: use, 2: create)",
        "apply_topo": "Apply large-scale topography DEM in simulation",
        "small_scale_topo": "Apply simulated small-scale fractal topography",
        "range_noise": "Enable synthetic range noise in simulation",
        "range_noise_mean_std": "Synthetic range noise [mean, std] in meters",
        "local_dem": "Use local DEM (LOLA)",
        "max_range_altitude": "Maximum range altitude cutoff in km",
        "sampling_rate": "Laser altimeter sampling rate in Hz",
        "vecopts": "Dictionary of SPICE spacecraft, body, frame, and instrument identifiers",
    }

    @staticmethod
    def check_consistency():

        XovOpt.set("rawdir", f'{XovOpt.get("basedir")}raw/'),
        XovOpt.set("outdir", f'{XovOpt.get("basedir")}out/'),
        XovOpt.set("auxdir", f'{XovOpt.get("basedir")}aux/'),
        XovOpt.set("tmpdir", f'{XovOpt.get("basedir")}tmp/'),

        XovOpt.set("import_abmat",
                   (False, XovOpt.get("outdir") + "sim/BS2_0/0res_1amp/Abmat*.pkl")),
        XovOpt.set("pert_cloop", {'orb': XovOpt.get("pert_cloop_orb"),
                                  'glo': XovOpt.get("pert_cloop_glo")}),

        # if get doesn't work, use this
        if XovOpt.__conf['body'] != XovOpt.get("vecopts")['PLANETNAME']:
            raise NameError(f"Body name {XovOpt.__conf['body']}"
                            f" is inconsistent with vecopts attr "
                            f"{XovOpt.get('vecopts')['PLANETNAME']}."
                            f" Please update vecopts via XovOpt.set.")
        
        if XovOpt.get("msrm_sampl") % 2 != 0:
            raise NameError(f'msrm_sampl config not accepted! Should be an even int')

    @staticmethod
    def get(name):
        return XovOpt.__conf[name]

    @staticmethod
    def set(name, value):
        if name in XovOpt.__setters:
            XovOpt.__conf[name] = value
            print(f"### XovOpt.{name} updated to {value}.")
        else:
            raise NameError("Name not accepted in XovOpt.set() method")

    @staticmethod
    def display():
        print(XovOpt.__conf)

    @staticmethod
    def to_dict():
        return XovOpt.__conf

    @staticmethod
    def clone(opts):
        # print("- Updating XovOpt")
        XovOpt.__conf = opts.copy()

    @staticmethod
    def to_dataframe(extra_info=None, include_descriptions=True):
        """Convert current XovOpt settings (and optional run metadata/paths) to a pandas DataFrame."""
        rows = []
        for key, value in XovOpt.__conf.items():
            row = {"option": key, "value": value}
            if include_descriptions:
                row["description"] = XovOpt.__descriptions.get(key, "")
            rows.append(row)

        if extra_info:
            for key, value in extra_info.items():
                row = {"option": f"run.{key}", "value": value}
                if include_descriptions:
                    row["description"] = "Run metadata / file path"
                rows.append(row)

        return pd.DataFrame(rows)

    @staticmethod
    def save(filnam=None, program=None, extra_info=None, timestamp=True):
        """Save current XovOpt configuration and optional run paths/metadata to disk.

        Supports CSV/text (via pandas DataFrame), JSON (.json), and pickle (.pkl).
        When ``filnam`` is omitted, writes a dedicated timestamped CSV file inside
        ``XovOpt.get("outdir")``. Returns the written file path.
        """
        if filnam is None:
            outdir = XovOpt.__conf.get("outdir") or "out/"
            os.makedirs(outdir, exist_ok=True)
            parts = ["xovopt"]
            if program:
                parts.append(str(program))
            if timestamp:
                parts.append(dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
            base = "_".join(parts)
            filnam = os.path.join(outdir, f"{base}.csv")
            if timestamp and os.path.exists(filnam):
                idx = 1
                while os.path.exists(os.path.join(outdir, f"{base}_{idx}.csv")):
                    idx += 1
                filnam = os.path.join(outdir, f"{base}_{idx}.csv")
        else:
            parent = os.path.dirname(filnam)
            if parent:
                os.makedirs(parent, exist_ok=True)

        run_meta = {"timestamp": dt.datetime.now().isoformat(timespec="seconds")}
        if program:
            run_meta["program"] = program
        if extra_info:
            run_meta.update(extra_info)

        ext = os.path.splitext(filnam)[1].lower()
        if ext == ".json":
            payload = {
                "metadata": run_meta,
                "options": XovOpt.__conf,
                "descriptions": {
                    k: XovOpt.__descriptions.get(k, "") for k in XovOpt.__conf
                },
            }
            with open(filnam, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, default=str)
        elif ext == ".pkl":
            payload = {
                "metadata": run_meta,
                "options": XovOpt.__conf.copy(),
                "dataframe": XovOpt.to_dataframe(extra_info=run_meta),
            }
            with open(filnam, "wb") as fh:
                pickle.dump(payload, fh, protocol=-1)
        else:
            df = XovOpt.to_dataframe(extra_info=run_meta)
            df.to_csv(filnam, index=False)

        print(f"### XovOpt saved to {filnam}.")
        return filnam

    @staticmethod
    def dump(filnam=None, program=None, extra_info=None, timestamp=True):
        """Alias for ``XovOpt.save``."""
        return XovOpt.save(
            filnam=filnam,
            program=program,
            extra_info=extra_info,
            timestamp=timestamp,
        )

# example, suppose importing
# from config import Options
if __name__ == '__main__':

    print(XovOpt.get("vecopts"))

    opt = XovOpt()
    print(opt.get("vecopts"))

    print(opt.get("body"))
    opt.set("body","MOON") # this causes an issue
    print(opt.get("body"))

    print(opt.get("tmpdir"))
    opt.set("basedir",'/explore/nobackup/people/sberton2/MLA/')

    opt.check_consistency()
    print(opt.get("tmpdir"))
