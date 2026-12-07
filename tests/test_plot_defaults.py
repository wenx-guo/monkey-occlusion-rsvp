"""Regression checks for scientific plot selection and PDF export defaults."""

import argparse
import importlib
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from statsmodels.stats.multitest import multipletests

from decoding import plot_ctd
from dnn import plot_rsa
from dnn.supplementary_figures import common, generate_all, neural
from encoding import _shared, plot_factorized_encoding_examples
from latency_analysis import plots as latency_plots
from selectivity_analysis import plots as selectivity_plots


class ParsedDefaults(Exception):
    def __init__(self, namespace):
        self.namespace = namespace


def capture_defaults(main):
    parse_args = argparse.ArgumentParser.parse_args

    def capture(parser, args=None, namespace=None):
        parsed = parse_args(parser, [] if args is None else args, namespace)
        raise ParsedDefaults(parsed)

    with patch.object(argparse.ArgumentParser, "parse_args", capture):
        try:
            main()
        except ParsedDefaults as captured:
            return captured.namespace
    raise AssertionError("CLI did not parse arguments")


class PlotDefaultsTests(unittest.TestCase):
    def test_plot_entry_points_default_to_pdf_and_main_figure_settings(self):
        modules = [
            "decoding.plot_ctd", "decoding.plot_cd",
            "decoding.plot_semi_parametric_gat_model",
            "mds.mds_plot", "mds.variance_partitioning",
            "dnn.plot_rsa", "dnn.supplementary_figures.generate_all",
            "latency_analysis.__main__", "latency_analysis.plots",
            "selectivity_analysis.__main__", "selectivity_analysis.plots",
        ]
        defaults = {}
        for name in modules:
            with self.subTest(module=name):
                module = importlib.import_module(name)
                main = getattr(module, "main", None)
                if main is None:
                    main = lambda: runpy.run_module(name, run_name="__main__")
                defaults[name] = capture_defaults(main)
                self.assertEqual(defaults[name].format, "pdf")
        self.assertFalse(defaults["decoding.plot_cd"].match_neurons)
        self.assertEqual(defaults["decoding.plot_cd"].analysis, "isolated_vs_fragment_decoding")
        self.assertEqual(defaults["mds.mds_plot"].n_components, 2)
        self.assertTrue(defaults["mds.mds_plot"].signed_sqrt)
        self.assertEqual(defaults["mds.mds_plot"].peak_time_reference, "raw")
        self.assertTrue(defaults["mds.mds_plot"].align_rois)
        self.assertEqual(defaults["dnn.plot_rsa"].compare_method, "corr")
        self.assertEqual(set(defaults["dnn.plot_rsa"].monkey), {"M1", "M2"})
        self.assertEqual(defaults["dnn.supplementary_figures.generate_all"].compare_method, "corr")

    def test_encoding_selects_baseline_when_raw_and_baseline_fits_exist(self):
        names = [
            "factorized_encoding_model_performance",
            "plot_factorized_encoding_complexity",
            "plot_factorized_encoding_examples",
            "plot_factorized_encoding_parameters",
            "plot_factorized_encoding_temporal_modes",
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for variant in ("full", "baseline-subtracted"):
                target = root / (variant + "_fit")
                target.mkdir()
                import json
                (target / "fit_metadata.json").write_text(json.dumps({
                    "configuration": {"variant": variant, "analysis_end": 450, "window_end": 450}
                }))
            for name in names:
                with self.subTest(module=name):
                    module = importlib.import_module("encoding." + name)
                    defaults = capture_defaults(module.main)
                    self.assertEqual(defaults.config, "baseline-subtracted")
                    self.assertIn(defaults.format, ("pdf", ["pdf"]))
                    self.assertEqual(
                        _shared.select_configuration(root, defaults.config).name,
                        "baseline-subtracted_fit",
                    )

    def test_ctd_defaults_require_separate_one_ms_results(self):
        args = plot_ctd.build_parser().parse_args([])
        self.assertEqual(args.same_time_source, "same-time")
        self.assertEqual(args.classifier, "linear_discriminant")
        self.assertEqual(args.population, "neuron_matched")
        self.assertEqual(args.format, "pdf")
        components = {
            monkey: {"front_dif_only": xr.DataArray(
                [0, 0], dims="session", coords={"session": [f"{monkey}_01012018", f"{monkey}_02012018"]}
            )}
            for monkey in ("M1", "M2")
        }
        with patch.object(plot_ctd, "load_component_results", return_value="one-ms") as loader:
            self.assertEqual(plot_ctd.load_same_time_results(args, components, Path("ctd")), "one-ms")
            self.assertEqual(loader.call_args.args[0], plot_ctd.ROOT / "output/same_time_decoding/linear_discriminant/neuron_matched/1ms")
        with patch.object(plot_ctd, "load_component_results", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(FileNotFoundError, "Required same-time results"):
                plot_ctd.load_same_time_results(args, components, Path("ctd"))
        args.same_time_source = "ctd-diagonal"
        with patch.object(plot_ctd, "load_component_results") as loader:
            self.assertIsNone(plot_ctd.load_same_time_results(args, components, Path("ctd")))
            loader.assert_not_called()

    def test_mode_example_defaults_to_teo2_and_honors_explicit_selection(self):
        frame = pd.DataFrame([
            {"session_uid": session, "ROI": roi, "model": model, "n_neurons": neurons, "R2_full_tensor": score}
            for session, roi, neurons, score in [
                ("M1_01012018", "TEO1", 200, 0.9),
                ("M2_01012018", "TEO2", 40, 0.2),
                ("M2_02012018", "TEO2", 80, 0.4),
            ]
            for model in plot_factorized_encoding_examples.COMPONENT_MODELS
        ])
        selected, _ = plot_factorized_encoding_examples.select_component_session(frame)
        self.assertEqual(set(selected.ROI), {"TEO2"})
        self.assertEqual(set(selected.session_uid), {"M2_02012018"})
        selected, _ = plot_factorized_encoding_examples.select_component_session(frame, "TEO1")
        self.assertEqual(set(selected.ROI), {"TEO1"})
        selected, _ = plot_factorized_encoding_examples.select_component_session(frame, "TEO2", "M2_01012018")
        self.assertEqual(set(selected.session_uid), {"M2_01012018"})

    def test_rsa_model_comparisons_default_to_holm(self):
        rng = np.random.default_rng(123)
        results = pd.DataFrame([
            {"model_name": model, "session": session, "joint_corr": value}
            for model, mean in [("BL(5)", 0.4), ("BT(5)", 0.25), ("BR(5)", 0.22)]
            for session, value in enumerate(rng.normal(mean, 0.08, 8))
        ])
        comparisons = plot_rsa.compare_models(results)
        expected = multipletests(comparisons.p, method="holm")[1]
        np.testing.assert_allclose(comparisons.p_corrected, expected)

    def test_latency_defaults_write_only_fifty_percent_pdf(self):
        from latency_analysis.__main__ import main
        defaults = capture_defaults(main)
        self.assertEqual(defaults.thresholds, [0.5])
        self.assertEqual(defaults.kernel, "causal")
        self.assertEqual(defaults.format, "pdf")
        curves, sessions, deltas = [], [], []
        for monkey in ("M1", "M2"):
            for session in ("01012018", "02012018"):
                for roi in ("V4", "TEO"):
                    for time in (-75, 0, 75, 150, 250):
                        curves.append(dict(monkey=monkey, session=session, roi=roi, time_ms=time, normalized_rate=np.exp(-((time - 100) / 80) ** 2)))
                    for threshold in (0.1, 0.5):
                        sessions.append(dict(monkey=monkey, session=session, roi=roi, threshold=threshold, latency_ms=70 + 10 * (roi == "TEO") + int(session[:2])))
                for threshold in (0.1, 0.5):
                    deltas.append(dict(monkey=monkey, session=session, threshold=threshold, delta_ms=10))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            latency_plots.make_plots(pd.DataFrame(curves), pd.DataFrame(sessions), pd.DataFrame(deltas), "causal", output)
            self.assertEqual([p.name for p in output.iterdir()], ["latency_causal_50pct.pdf"])
            self.assertTrue((output / "latency_causal_50pct.pdf").read_bytes().startswith(b"%PDF"))

    def test_selectivity_defaults_plot_face_pdf_and_keep_animacy_available(self):
        from selectivity_analysis.__main__ import main
        defaults = capture_defaults(main)
        self.assertEqual(defaults.contrasts, ["face"])
        self.assertEqual(defaults.format, "pdf")
        rows = []
        for monkey, roi, label in [("M1", "V4", "V4"), ("M2", "V4", "V4"), ("M1", "TEO", "TEO1"), ("M2", "TEO", "TEO2")]:
            for session in ("01012018", "02012018"):
                for contrast in ("face", "animacy"):
                    for value in (-0.6, -0.1, 0.3, 0.7):
                        rows.append(dict(monkey=monkey, roi=roi, analysis_roi=label, session=session, contrast=contrast, mu_positive_hz=10 * (1 + value), mu_negative_hz=10 * (1 - value), baseline_positive_hz=2, baseline_negative_hz=2))
        with tempfile.TemporaryDirectory() as directory:
            results, output = Path(directory) / "results", Path(directory) / "figures"
            results.mkdir()
            selectivity_plots.make_plots(pd.DataFrame(rows), results, output)
            self.assertTrue((output / "selectivity_face.pdf").read_bytes().startswith(b"%PDF"))
            self.assertFalse((output / "selectivity_animacy.pdf").exists())
            self.assertFalse(list(output.rglob("*.svg")))
            self.assertFalse(list(output.rglob("*.png")))
            selectivity_plots.make_plots(pd.DataFrame(rows), results, output, contrasts=("animacy",))
            self.assertTrue((output / "selectivity_animacy.pdf").exists())
            with self.assertRaisesRegex(ValueError, "No defined selectivity indices for: face"):
                selectivity_plots.make_plots(
                    pd.DataFrame(rows).query("contrast == 'animacy'"), results, output
                )

    def test_network_figure_export_defaults_to_pdf(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "network"
            common.save_figure(target, plt.figure(), pd.DataFrame({"score": [0.5]}))
            self.assertTrue(target.with_suffix(".pdf").read_bytes().startswith(b"%PDF"))
            self.assertTrue(target.with_suffix(".csv").exists())
            self.assertFalse(target.with_suffix(".svg").exists())

    def test_rdm_snapshots_include_250_ms_and_pool_all_six_times(self):
        rng = np.random.default_rng(22)
        times = np.arange(0, 451, 10)
        vectors = rng.normal(size=(12, 2016))
        actual = rng.normal(size=(len(times), 2016))
        stims = list(map(str, range(64)))
        predicted = neural.mapped_rdm(vectors, 20, 20, times)
        score = generate_all.compare_rdm_vectors(
            generate_all.prepare_rdm_vectors(actual, "corr"),
            generate_all.prepare_rdm_vectors(predicted, "corr"), "corr",
        ).item()
        fits = pd.DataFrame([
            dict(model=model, session="01012018", timestep=12, teo_layer="conv-1", teo_start_time=20, duration=20, teo_corr=score)
            for model in common.BASE
        ])
        captured = {}

        def capture_rows(rows, snapshots, *args):
            captured["rows"], captured["times"] = rows, snapshots
            return plt.figure(), pd.DataFrame({"time": snapshots}), {}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for model in common.BASE:
                (root / f"{model}.npz").touch()
            selected = SimpleNamespace(monkey="M2", session="01012018", roi="TEO")
            with patch.object(generate_all, "load_neural", return_value=(actual, times, stims)), patch.object(generate_all, "load_model_cache", return_value=({"conv-1": vectors}, {"timesteps": 12})), patch.object(generate_all, "rdm_comparison", side_effect=capture_rows):
                generate_all.plot_dynamics(root, selected, fits, root, root, root / "category.nc")
            np.testing.assert_array_equal(captured["times"], np.arange(50, 301, 50))
            indices = np.searchsorted(times, captured["times"])
            expected, _ = neural.global_zscore(actual, indices)
            np.testing.assert_allclose(captured["rows"][0]["values"], expected[indices])
            self.assertEqual(captured["rows"][1]["values"].shape, (6, 2016))
            self.assertTrue(list((root / "fig_s2").glob("*.pdf")))


if __name__ == "__main__":
    unittest.main()
