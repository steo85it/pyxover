import copy
import glob
import json
import os
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from accumxov import AccumXov
from accumxov.Amat import Amat
from accumxov.accum_opt import AccOpt
from config import XovOpt
from pyaltsim import PyAltSim
from pygeoloc import PyGeoloc
from pygeoloc.ground_track import gtrack
from pyxover import PyXover
from pyxover.xov_utils import get_ds_attrib
from xovutil.project_coord import project_stereographic


class TestXovOptOutputFile(unittest.TestCase):
    def setUp(self):
        self._orig_xovopt = copy.deepcopy(XovOpt.to_dict())
        self._orig_accopt = copy.deepcopy(AccOpt.to_dict())
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmpdir_path = self._tmpdir.name + os.sep
        XovOpt.set("outdir", self.tmpdir_path)

    def tearDown(self):
        XovOpt.clone(self._orig_xovopt)
        for key, val in self._orig_accopt.items():
            AccOpt.set(key, val)
        self._tmpdir.cleanup()

    def test_to_dataframe_includes_all_options_and_descriptions(self):
        df = XovOpt.to_dataframe(extra_info={"input_files": ["a.TAB", "b.TAB"]})
        self.assertEqual(list(df.columns), ["option", "value", "description"])

        options_set = set(df["option"])
        for key in XovOpt.to_dict():
            self.assertIn(key, options_set)
        self.assertIn("run.input_files", options_set)

        conf_rows = df[~df["option"].str.startswith("run.")]
        self.assertTrue((conf_rows["description"].str.len() > 0).all())

    def test_save_and_dump_create_unique_csv_files_in_outdir(self):
        path1 = XovOpt.save(program="PyXover", extra_info={"input_files": ["x.pkl"]})
        path2 = XovOpt.dump(program="PyXover", extra_info={"input_files": ["y.pkl"]})

        self.assertTrue(os.path.isfile(path1))
        self.assertTrue(os.path.isfile(path2))
        self.assertNotEqual(path1, path2)
        self.assertTrue(path1.startswith(self.tmpdir_path))
        self.assertIn("xovopt_PyXover_", os.path.basename(path1))

        df1 = pd.read_csv(path1)
        self.assertIn("instrument", set(df1["option"]))
        self.assertIn("run.program", set(df1["option"]))
        self.assertIn("run.input_files", set(df1["option"]))
        prog_val = df1.loc[df1["option"] == "run.program", "value"].iloc[0]
        self.assertEqual(prog_val, "PyXover")

    def test_save_json_and_pkl_formats(self):
        json_path = os.path.join(self.tmpdir_path, "nested", "xovopt.json")
        pkl_path = os.path.join(self.tmpdir_path, "nested", "xovopt.pkl")

        out_json = XovOpt.save(filnam=json_path, program="AccumXov", extra_info={"abmat": "a.pkl"})
        out_pkl = XovOpt.save(filnam=pkl_path, program="AccumXov", extra_info={"abmat": "a.pkl"})

        self.assertEqual(out_json, json_path)
        self.assertEqual(out_pkl, pkl_path)

        with open(json_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        self.assertEqual(payload["metadata"]["program"], "AccumXov")
        self.assertEqual(payload["metadata"]["abmat"], "a.pkl")
        self.assertIn("instrument", payload["options"])
        self.assertIn("instrument", payload["descriptions"])

        with open(pkl_path, "rb") as fh:
            pkl_payload = pickle.load(fh)
        self.assertEqual(pkl_payload["metadata"]["program"], "AccumXov")
        self.assertIsInstance(pkl_payload["dataframe"], pd.DataFrame)

    def test_accopt_to_dict(self):
        d = AccOpt.to_dict()
        self.assertIsInstance(d, dict)
        self.assertIn("huber_threshold", d)
        self.assertIn("compute_vce", d)

    def test_pyaltsim_writes_dedicated_options_file(self):
        rawdir = os.path.join(self.tmpdir_path, "raw") + os.sep
        outdir = os.path.join(self.tmpdir_path, "out") + os.sep
        auxdir = os.path.join(self.tmpdir_path, "aux") + os.sep
        tmpdir = os.path.join(self.tmpdir_path, "tmp") + os.sep
        os.makedirs(rawdir, exist_ok=True)
        os.makedirs(auxdir, exist_ok=True)

        XovOpt.set("instrument", "BELA")
        XovOpt.set("body", "MERCURY")
        XovOpt.set("rawdir", rawdir)
        XovOpt.set("outdir", outdir)
        XovOpt.set("auxdir", auxdir)
        XovOpt.set("tmpdir", tmpdir)
        XovOpt.set("unittest", True)
        XovOpt.set("new_illumNG", True)
        XovOpt.set("small_scale_topo", False)
        XovOpt.set("parallel", False)

        fake_df = pd.DataFrame({"orbID": ["2604010000"], "ET_TX": [828320000.0]})

        def fake_sim_track(arg):
            _, _, _, target_dir = arg
            os.makedirs(target_dir, exist_ok=True)
            tab_path = os.path.join(target_dir, "BELASIMRDR2604010000.TAB")
            pd.DataFrame({"a": [1]}).to_csv(tab_path, index=False)

        with patch("pyaltsim.PyAltSim.spice.furnsh"), \
             patch("pyaltsim.PyAltSim.prepro_BELA_sim", return_value=fake_df), \
             patch("pyaltsim.PyAltSim.sim_track", side_effect=fake_sim_track):
            PyAltSim.main([20, 3, "SIM_26/BE0/3res_20amp/", "2604", XovOpt.to_dict()])

        saved_files = sorted(glob.glob(os.path.join(outdir, "xovopt_PyAltSim_*.csv")))
        self.assertEqual(len(saved_files), 1)
        df = pd.read_csv(saved_files[0])
        self.assertEqual(df.loc[df["option"] == "run.program", "value"].iloc[0], "PyAltSim")
        self.assertEqual(df.loc[df["option"] == "run.epos_in", "value"].iloc[0], "2604")
        self.assertIn("BELASIMRDR2604010000.TAB", df.loc[df["option"] == "run.output_files", "value"].iloc[0])

    def test_pygeoloc_writes_dedicated_options_file(self):
        repo_tests_dir = os.path.dirname(os.path.abspath(__file__))
        orig_cwd = os.getcwd()
        outdir = os.path.join(self.tmpdir_path, "out") + os.sep
        tmpdir = os.path.join(self.tmpdir_path, "tmp") + os.sep
        os.makedirs(outdir, exist_ok=True)
        os.makedirs(tmpdir, exist_ok=True)

        os.chdir(repo_tests_dir)
        try:
            XovOpt.set("body", "MERCURY")
            XovOpt.set("instrument", "MLA")
            XovOpt.set("local", True)
            XovOpt.set("parallel", False)
            XovOpt.set("expopt", "BS0")
            XovOpt.set("new_gtrack", 2)
            XovOpt.set("SpInterp", 1)
            XovOpt.set("basedir", "MLA/data/")
            XovOpt.check_consistency()
            XovOpt.set("outdir", outdir)
            XovOpt.set("tmpdir", tmpdir)

            with patch.object(gtrack, "setup", return_value=None):
                PyGeoloc.main(["1201", "SIM_12/BS0/0res_1amp/", "sim/BS0_0/0res_1amp/gtrack_12", None, 0, XovOpt.to_dict()])
        finally:
            os.chdir(orig_cwd)

        geoloc_opts = sorted(glob.glob(os.path.join(outdir, "xovopt_PyGeoloc_*.csv")))
        self.assertEqual(len(geoloc_opts), 1)
        df_geo = pd.read_csv(geoloc_opts[0])
        self.assertEqual(df_geo.loc[df_geo["option"] == "run.program", "value"].iloc[0], "PyGeoloc")
        self.assertIn("MLASCIRDR1201011014.TAB", df_geo.loc[df_geo["option"] == "run.input_files", "value"].iloc[0])

    def test_pyxover_and_accumxov_write_dedicated_options_files(self):
        outdir = os.path.join(self.tmpdir_path, "out") + os.sep
        tmpdir = os.path.join(self.tmpdir_path, "tmp") + os.sep
        os.makedirs(outdir, exist_ok=True)
        os.makedirs(tmpdir, exist_ok=True)

        XovOpt.set("body", "MERCURY")
        XovOpt.set("instrument", "MLA")
        XovOpt.set("local", True)
        XovOpt.set("parallel", False)
        XovOpt.set("partials", False)
        XovOpt.set("expopt", "BS0")
        XovOpt.set("new_xov", 2)
        XovOpt.set("new_algo", True)
        XovOpt.set("msrm_sampl", 2)
        XovOpt.set("n_interp", 2)
        XovOpt.check_consistency()
        XovOpt.set("outdir", outdir)
        XovOpt.set("tmpdir", tmpdir)
        AccOpt.check_consistency()

        # Build two crossing synthetic ground tracks in gtrack_12 and gtrack_13
        n = 21
        gdir_12 = os.path.join(outdir, "sim/BS0_0/0res_1amp/gtrack_12")
        gdir_13 = os.path.join(outdir, "sim/BS0_0/0res_1amp/gtrack_13")
        os.makedirs(gdir_12, exist_ok=True)
        os.makedirs(gdir_13, exist_ok=True)

        lons_12 = np.linspace(-2.0, 2.0, n)
        lats_12 = np.full(n, 60.0)
        xs_12, ys_12 = project_stereographic(lons_12, lats_12, 0.0, 90.0, 2440.0)

        lons_13 = np.zeros(n)
        lats_13 = np.linspace(58.0, 62.0, n)
        xs_13, ys_13 = project_stereographic(lons_13, lats_13, 0.0, 90.0, 2440.0)

        for gdir, tid, xs, ys, lons, lats, r_vals in [
            (gdir_12, "1201011014", xs_12, ys_12, lons_12, lats_12, np.full(n, 10.0)),
            (gdir_13, "1301010741", xs_13, ys_13, lons_13, lats_13, np.full(n, 12.0)),
        ]:
            tr = gtrack(XovOpt.to_dict())
            tr.name = tid
            _, etbcs, pars = get_ds_attrib()
            df_data = {
                "ET_TX": np.linspace(378685380.0, 378685391.0, n),
                "TOF": np.full(n, 0.001),
                "orbID": [tid] * n,
                "seqid": np.arange(n, dtype=int),
                "ET_BC": np.linspace(378685380.0, 378685391.0, n),
                "offnadir": np.zeros(n),
                "LON": lons,
                "LAT": lats,
                "R": r_vals,
                "X_stgprj": xs,
                "Y_stgprj": ys,
                "dt": np.linspace(0.0, 11.0, n),
            }
            for col in pars + etbcs:
                df_data[col] = np.zeros(n)
            tr.ladata_df = pd.DataFrame(df_data)
            tr.save_df(os.path.join(gdir, f"gtrack_ladata_{tid}.parquet"))
            tr.save(os.path.join(gdir, f"gtrack_{tid}.pkl"))

        PyXover.main(["0", "sim/BS0_0/0res_1amp/gtrack_", "sim/BS0_0/0res_1amp/", ("12", "13"), 0, XovOpt.to_dict()])

        pyxover_opts = sorted(glob.glob(os.path.join(outdir, "xovopt_PyXover_*.csv")))
        self.assertEqual(len(pyxover_opts), 1)
        df_xov = pd.read_csv(pyxover_opts[0])
        self.assertEqual(df_xov.loc[df_xov["option"] == "run.program", "value"].iloc[0], "PyXover")
        self.assertIn("gtrack_12", df_xov.loc[df_xov["option"] == "run.gtrack_dirs", "value"].iloc[0])

        # Also test AccumXov using the committed MLA template Amat's xov object
        repo_tests_dir = os.path.dirname(os.path.abspath(__file__))
        template_amat = Amat(vecopts=XovOpt.get("vecopts")).load(
            os.path.join(repo_tests_dir, "MLA", "mla_pipel_test_out.pkl")
        )
        xov_dir = os.path.join(outdir, "sim/BS0_0/0res_1amp/xov")
        os.makedirs(xov_dir, exist_ok=True)
        template_amat.xov.save(os.path.join(xov_dir, "xov_12_13.pkl"))

        XovOpt.set("partials", True)
        with patch("accumxov.AccumXov.load_combine", return_value=template_amat.xov):
            AccumXov.main([["sim/BS0_0/0res_1amp/"], "sim", 0, XovOpt.to_dict()])

        accum_opts = sorted(glob.glob(os.path.join(outdir, "xovopt_AccumXov_*.csv")))
        self.assertEqual(len(accum_opts), 1)
        df_acc = pd.read_csv(accum_opts[0])
        self.assertEqual(df_acc.loc[df_acc["option"] == "run.program", "value"].iloc[0], "AccumXov")
        self.assertIn("xov_12_13.pkl", df_acc.loc[df_acc["option"] == "run.input_xov_files", "value"].iloc[0])
        self.assertIn("Abmat_sim_BS0_1_0res_1amp.pkl", df_acc.loc[df_acc["option"] == "run.abmat_path", "value"].iloc[0])
        self.assertIn("huber_threshold", df_acc.loc[df_acc["option"] == "run.accopt", "value"].iloc[0])

    def test_pyxover_full_end_path_and_accumxov_cov_only_write_options_files(self):
        outdir = os.path.join(self.tmpdir_path, "out") + os.sep
        tmpdir = os.path.join(self.tmpdir_path, "tmp") + os.sep
        os.makedirs(outdir, exist_ok=True)
        os.makedirs(tmpdir, exist_ok=True)

        XovOpt.set("body", "MERCURY")
        XovOpt.set("instrument", "MLA")
        XovOpt.set("parallel", False)
        XovOpt.set("partials", True)
        XovOpt.set("expopt", "BS0")
        XovOpt.set("compute_input_xov", False)
        XovOpt.check_consistency()
        XovOpt.set("outdir", outdir)
        XovOpt.set("tmpdir", tmpdir)
        AccOpt.check_consistency()

        fake_rough = pd.DataFrame({
            "LON": [0.0],
            "LAT": [60.0],
            "xOvID": [0],
            "orbA": ["1201011014"],
            "orbB": ["1301010741"],
            "mla_idA": [0],
            "mla_idB": [0],
        })
        with patch("pyxover.PyXover.retrieve_xov", return_value=fake_rough), \
             patch("pyxover.PyXover.xov_prc_iters_run", return_value=None):
            PyXover.main(["0", "sim/BS0_0/0res_1amp/gtrack_", "sim/BS0_0/0res_1amp/", ("12", "13"), 1, XovOpt.to_dict()])

        pyxover_opts = sorted(glob.glob(os.path.join(outdir, "xovopt_PyXover_*.csv")))
        self.assertEqual(len(pyxover_opts), 1)
        df_xov = pd.read_csv(pyxover_opts[0])
        self.assertEqual(str(df_xov.loc[df_xov["option"] == "run.iter_in", "value"].iloc[0]), "1")

        repo_tests_dir = os.path.dirname(os.path.abspath(__file__))
        template_amat = Amat(vecopts=XovOpt.get("vecopts")).load(
            os.path.join(repo_tests_dir, "MLA", "mla_pipel_test_out.pkl")
        )
        AccOpt.set("get_cov_only", True)
        with patch("accumxov.AccumXov.load_combine", return_value=template_amat.xov):
            AccumXov.main([["sim/BS0_0/0res_1amp/"], "sim", 0, XovOpt.to_dict()])

        accum_opts = sorted(glob.glob(os.path.join(outdir, "xovopt_AccumXov_*.csv")))
        self.assertEqual(len(accum_opts), 1)


if __name__ == "__main__":
    unittest.main()
