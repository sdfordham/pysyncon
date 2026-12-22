import unittest
import warnings
from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pysyncon import AugSynth, Dataprep, PenalizedSynth, RobustSynth, Synth
from pysyncon.sensitivity import SensitivityTest

matplotlib.use("Agg")


class TestSensitivity(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(294)
        self.data = pd.DataFrame(
            [
                {
                    "unit": u,
                    "year": t,
                    "outcome": u
                    + 0.3 * t
                    + rng.normal(0, 0.2)
                    + (2 if u == 1 and t >= 7 else 0),
                    "x": u + rng.normal(0, 0.2),
                }
                for u in range(1, 5)
                for t in range(1, 11)
            ]
        )
        self.base = dict(
            predictors=["x"],
            predictors_op="mean",
            dependent="outcome",
            unit_variable="unit",
            time_variable="year",
            treatment_identifier=1,
            controls_identifier=[2, 3, 4],
            time_predictors_prior=range(1, 7),
            time_optimize_ssr=range(1, 7),
            special_predictors=[("outcome", [2, 4, 6], "mean")],
        )

    def run_study(self, specs=(), **kwargs):
        args = dict(
            data=self.data,
            base_dataprep=self.base,
            specifications=specs,
            treatment_time=7,
            att_periods=[7, 8, 9, 10],
        )
        args.update(kwargs)
        result = SensitivityTest(args.pop("estimator", Synth))
        result.fit(**args)
        return result

    def test_native_estimators_match_direct_fits(self):
        for estimator, options in [
            (Synth, {}),
            (PenalizedSynth, {"lambda_": 0.45}),
            (AugSynth, {"lambda_": 0.2}),
            (RobustSynth, {"lambda_": 0.2, "sv_count": 2}),
        ]:
            with self.subTest(estimator=estimator):
                fit = estimator()
                fit.fit(dataprep=Dataprep(foo=self.data, **self.base), **options)
                study = self.run_study(estimator=estimator, fit_options=options)
                self.assertTrue(
                    study.summary.message.isna().all(), study.summary.message
                )
                np.testing.assert_allclose(study.get_fit().weights(round=None), fit.W)
                panel = self.data.pivot(index="year", columns="unit", values="outcome")
                expected = panel[1] - panel[[2, 3, 4]] @ fit.W
                np.testing.assert_allclose(study.paths.gap, expected, atol=1e-10)
                self.assertAlmostEqual(study.summary.att[0], expected.loc[7:].mean())
                self.assertEqual(
                    getattr(study.get_fit(), "V", None) is None, estimator is not Synth
                )

    def test_custom_estimator_methods_are_used(self):
        class Shifted(Synth):
            def _synthetic(self, Z0):
                return super()._synthetic(Z0) + 1

            def att(self, time_period):
                return {"att": 42.0}

        reference = self.run_study()
        result = self.run_study(estimator=Shifted)
        np.testing.assert_allclose(
            result.paths.synthetic, reference.paths.synthetic + 1
        )
        np.testing.assert_allclose(result.paths.gap, reference.paths.gap - 1)
        self.assertEqual(result.summary.att[0], 42.0)

    def test_incompatible_windows_do_not_change_the_policy_date(self):
        for estimator in [RobustSynth, AugSynth]:
            study = self.run_study(
                [{"name": "short", "time_optimize_ssr": [1, 2, 3]}],
                estimator=estimator,
                fit_options={
                    "lambda_": 1,
                    **({"sv_count": 1} if estimator is RobustSynth else {}),
                },
            )
            self.assertEqual(
                study.summary.query("status == 'failed'").spec_id.tolist(), ["short"]
            )
            self.assertIn("full pre-treatment", study.summary.message[1])

    def test_native_att_handles_finite_standard_error_when_sd_overflows(self):
        model = Synth()
        model.W = np.array([1.0])
        result = model.att(
            [0, 1],
            Z0=pd.DataFrame({"donor": [0.0, 0.0]}),
            Z1=pd.Series([1.7e308, -1.7e308]),
        )
        self.assertEqual(result["att"], 0)
        self.assertAlmostEqual(result["se"] / 1e308, 1.7)

    def test_extreme_post_gaps_keep_finite_att(self):
        cases = [
            ([1e308] * 4, 1e308),
            ([1e308, 1e308, -1e308, -1e308], 0.0),
            ([1e308, -1e308, 1e-200, 1e-200], 5e-201),
            ([0.0] * 4, 0.0),
            ([1e-200] * 4, 1e-200),
        ]
        for gaps, expected in cases:
            with self.subTest(gaps=gaps):
                data = self.data.copy()
                data.loc[data.year >= 7, "outcome"] = 0.0
                data.loc[(data.unit == 1) & (data.year >= 7), "outcome"] = gaps
                result = self.run_study(data=data)
                self.assertTrue(result.summary.message.isna().all())
                self.assertEqual(result.summary.att[0], expected)
                self.assertTrue(
                    np.isfinite(result.summary[["att", "pre_rmse", "fit_rmse"]])
                    .all()
                    .all()
                )
                self.assertEqual(result.dispersion()["estimated"], 1)

    def test_large_pre_gap_outside_fit_window(self):
        self.base["time_optimize_ssr"] = [4, 5, 6]
        self.base["special_predictors"] = []
        self.data.loc[(self.data.unit == 1) & (self.data.year == 1), "outcome"] = 1e200
        result = self.run_study()
        self.assertTrue(result.summary.message.isna().all())
        self.assertAlmostEqual(result.summary.pre_rmse[0] / 1e200, 1 / np.sqrt(6))
        self.assertTrue(np.isfinite(result.summary.fit_rmse[0]))

    def test_rms_scales_and_summary_guard(self):
        from pysyncon._statistics import _rms

        for scale in [0.0, np.nextafter(0.0, 1.0), 1e-200, 1e200, 1e308]:
            with self.subTest(scale=scale):
                self.assertEqual(_rms([scale, -scale]), scale)
        self.assertAlmostEqual(_rms([3e200, 4e200]) / 1e200, np.sqrt(12.5))
        with patch("pysyncon.sensitivity._rms", return_value=np.inf):
            result = self.run_study()
        self.assertEqual(result.summary.status.tolist(), ["failed"])
        self.assertTrue(
            result.summary[["att", "pre_rmse", "fit_rmse"]].isna().all().all()
        )
        self.assertTrue(result.paths.empty)
        self.assertIn("nonfinite summary", result.summary.message[0])

    def test_dispersion_uses_finite_estimates_and_stable_statistics(self):
        result = self.run_study()
        result.summary = pd.DataFrame(
            {"att": [1e308, 1e308, np.inf, -np.inf, np.nan], "status": ["ok"] * 5}
        )
        stats = result.dispersion()
        self.assertEqual(stats["estimated"], 2)
        self.assertEqual(stats["positive_share"], 1)
        self.assertEqual(stats["median"], 1e308)
        self.assertEqual(stats["std"], 0)
        result.summary.loc[:, "att"] = [1e200, -1e200, np.nan, np.nan, np.nan]
        self.assertAlmostEqual(result.dispersion()["std"] / 1e200, np.sqrt(2))
        result.summary.loc[:, "att"] = [1.7e308, -1.7e308, np.nan, np.nan, np.nan]
        self.assertTrue(np.isnan(result.dispersion()["std"]))

    def test_dispersion_preserves_spread_at_large_common_levels(self):
        result = self.run_study()
        high = np.nextafter(1e308, np.inf)
        cases = [
            ([1e308, high], (high - 1e308) / np.sqrt(2)),
            ([2.0, 4.0], np.sqrt(2)),
            ([1e308, -1e308], np.sqrt(2) * 1e308),
        ]
        for effects, expected in cases:
            with self.subTest(effects=effects):
                result.summary = pd.DataFrame({"att": effects, "status": ["ok", "ok"]})
                self.assertAlmostEqual(result.dispersion()["std"] / expected, 1.0)

    def test_baseline_matches_standalone_and_paths(self):
        for options in ({}, {"custom_V": np.array([0.4, 0.6])}):
            with self.subTest(options=options):
                result = self.run_study(fit_options=options)
                dp = Dataprep(foo=self.data, **self.base)
                model = Synth()
                model.fit(dp, **options)
                np.testing.assert_allclose(
                    result.get_fit().weights(round=None), model.W
                )
                self.assertAlmostEqual(
                    result.summary.att[0], model.att(range(7, 11))["att"]
                )
                self.assertAlmostEqual(result.summary.fit_rmse[0] ** 2, model.mspe())
                wide = self.data.pivot(index="year", columns="unit", values="outcome")
                reconstructed = (
                    wide[result.get_fit().weights(round=None).index]
                    @ result.get_fit().weights(round=None).to_numpy()
                )
                np.testing.assert_allclose(result.paths.synthetic, reconstructed)
                np.testing.assert_allclose(result.paths.gap, wide[1] - reconstructed)

    def test_order_and_independent_failures(self):
        result = self.run_study(
            [
                {"name": "reversed", "controls_identifier": [4, 3, 2]},
                {"name": "bad", "predictors": ["absent"]},
                {"name": "short", "time_optimize_ssr": [4, 5, 6]},
            ]
        )
        self.assertEqual(len(result.summary), 4)
        self.assertEqual(
            result.summary.query("status == 'failed'").spec_id.tolist(), ["bad"]
        )
        self.assertAlmostEqual(result.summary.att[0], result.summary.att[1])
        np.testing.assert_allclose(
            result.get_fit().W,
            result.get_fit("reversed").W,
        )
        self.assertEqual(result.summary.iloc[-1].status, "ok")
        self.assertEqual(
            result.metadata["designs"]["reversed"]["controls_identifier"], [4, 3, 2]
        )
        self.assertEqual(self.base["controls_identifier"], [2, 3, 4])

    def test_fixed_identity_and_pretreatment_guards(self):
        overrides = [
            {"dependent": "x"},
            {"treatment_identifier": 2},
            {"foo": self.data},
            {"time_optimize_ssr": [1, 7]},
            {"time_predictors_prior": [2, 8]},
            {"special_predictors": [("outcome", [3, 7], "mean")]},
            {"time_optimize_ssr": [1, 99]},
            {"controls_identifier": [2, 2]},
            {"controls_identifier": []},
            {"controls_identifier": [1, 2]},
            {"time_predictors_prior": []},
            {"predictors": [], "special_predictors": []},
        ]
        specs = [{"name": str(i), **override} for i, override in enumerate(overrides)]
        result = self.run_study(specs)
        self.assertEqual((result.summary.status == "failed").sum(), len(specs))
        self.assertEqual(len(result.paths), 10)

    def test_contaminated_donors(self):
        result = self.run_study(
            [{"name": "clean", "controls_identifier": [2, 3]}], excluded_donors=[4]
        )
        self.assertEqual(
            result.summary.query("status == 'failed'").spec_id.tolist(), ["baseline"]
        )
        self.assertEqual(result.summary.status.tolist(), ["failed", "ok"])

    def test_missing_att_observation_does_not_shorten_period(self):
        data = self.data.copy()
        data.loc[(data.unit == 4) & (data.year == 8), "outcome"] = np.nan
        result = self.run_study(
            [{"name": "complete", "controls_identifier": [2, 3]}], data=data
        )
        self.assertEqual(result.summary.status.tolist(), ["failed", "ok"])
        self.assertEqual(result.metadata["att_periods"], [7, 8, 9, 10])

    def test_invalid_registry_or_study_raises(self):
        for kwargs in [
            dict(specifications=[{"name": "a"}, {"name": "a"}]),
            dict(att_periods=[]),
            dict(att_periods=[7, 7]),
            dict(att_periods=[6, 7]),
            dict(att_periods=[99]),
            dict(estimator=object),
            dict(fit_options={"X0": None}),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.run_study(**kwargs)

    def test_nonconvergence_is_visible_and_retains_estimate(self):
        result = self.run_study(fit_options={"optim_options": {"maxiter": 1}})
        self.assertEqual(result.summary.status.tolist(), ["warning"])
        self.assertTrue(np.isfinite(result.summary.att[0]))
        self.assertFalse(result.get_fit().optimization_result.success)
        self.assertTrue(result.warnings.message.str.contains("did not converge").any())

    def test_inner_nonconvergence_is_visible(self):
        from scipy.optimize import minimize

        def failed(*args, **kwargs):
            res = minimize(*args, **kwargs)
            res.success, res.message = False, "test failure"
            return res

        with patch("pysyncon.base.minimize", side_effect=failed):
            result = self.run_study(fit_options={"custom_V": np.array([0.5, 0.5])})
            with self.assertWarnsRegex(RuntimeWarning, "Donor-weight"):
                standalone = Synth()
                standalone.fit(
                    dataprep=Dataprep(foo=self.data, **self.base),
                    custom_V=np.array([0.5, 0.5]),
                )
        self.assertEqual(result.summary.status.tolist(), ["warning"])
        self.assertTrue(result.warnings.message.str.contains("Donor-weight").all())
        np.testing.assert_array_equal(
            result.get_fit().weights(round=None), standalone.W
        )

    def test_all_failed_plot_and_dispersion(self):
        result = self.run_study(excluded_donors=[2, 3, 4])
        self.assertEqual(result.dispersion()["failed"], 1)
        self.assertTrue(np.isnan(result.dispersion()["positive_share"]))
        self.assertEqual(
            result.paths.columns.tolist(),
            ["spec_id", "fold_id", "time", "observed", "synthetic", "gap"],
        )
        ax = result.plot()
        self.assertEqual(len(ax.collections), 0)
        self.assertEqual([t.get_text() for t in ax.texts], ["failed"])
        plt.close(ax.figure)

    def test_donor_warnings_identify_search_and_final_solves(self):
        from scipy.optimize import minimize

        with patch("pysyncon.base.minimize", wraps=minimize) as optimizer:
            self.run_study()
        for target, context in (
            (1, "predictor-weight search"),
            (optimizer.call_count, "final donor-weight solve"),
        ):
            calls = 0

            def failed(*args, **kwargs):
                nonlocal calls
                calls += 1
                result = minimize(*args, **kwargs)
                if calls == target:
                    result.success, result.message = False, "test failure"
                return result

            with patch("pysyncon.base.minimize", side_effect=failed):
                result = self.run_study()
            self.assertEqual(result.summary.status.tolist(), ["warning"])
            self.assertEqual(len(result.warnings), 1)
            self.assertIn(context, result.warnings.message[0])
            self.assertTrue(np.isfinite(result.summary.att[0]))

    def test_no_post_outcome_information_used_for_weights(self):
        original = self.run_study()
        altered = self.data.copy()
        altered.loc[(altered.unit == 1) & (altered.year >= 7), "outcome"] += 5000
        updated = self.run_study(data=altered)
        np.testing.assert_array_equal(
            original.get_fit().weights(round=None),
            updated.get_fit().weights(round=None),
        )
        self.assertAlmostEqual(updated.summary.att[0] - original.summary.att[0], 5000)

    def test_exclusions_require_a_collection_of_known_unit_ids(self):
        for excluded in ("4", b"4", ["4"], [99]):
            with self.subTest(excluded=excluded), self.assertRaisesRegex(
                ValueError, "excluded_donors"
            ), patch.object(Synth, "fit") as fit:
                self.run_study(excluded_donors=excluded)
            fit.assert_not_called()

    def test_custom_predictor_weights_cannot_be_reassigned(self):
        self.data["y"] = self.data.x**2
        result = self.run_study(
            [
                {"name": "predictor", "predictors": ["y"]},
                {"name": "special", "special_predictors": [("outcome", [1], "mean")]},
                {"name": "window", "time_optimize_ssr": [4, 5, 6]},
            ],
            fit_options={"custom_V": [0.9, 0.1]},
        )
        self.assertEqual(
            result.summary.query("status == 'failed'").spec_id.tolist(),
            ["predictor", "special"],
        )
        self.assertTrue(result.summary.message.dropna().str.contains("custom_V").all())
        self.assertTrue(np.isfinite(result.summary.att.iloc[[0, 3]]).all())

    def test_each_model_builds_one_synthetic_path(self):
        class CountingSynth(Synth):
            calls = 0

            def _synthetic(self, Z0):
                self.calls += 1
                return super()._synthetic(Z0)

        result = self.run_study(estimator=CountingSynth)
        self.assertEqual(result.get_fit().calls, 1)
        self.assertNotIn("versions", result.metadata)

    def test_custom_gap_method_is_respected(self):
        class Reversed(Synth):
            def _gaps(self, Z0, Z1):
                return -super()._gaps(Z0, Z1)

        normal = self.run_study()
        reversed_fit = self.run_study(estimator=Reversed)
        np.testing.assert_allclose(reversed_fit.paths.gap, -normal.paths.gap)
        self.assertAlmostEqual(reversed_fit.summary.att[0], -normal.summary.att[0])

    def test_unselected_units_do_not_expand_the_common_trajectory(self):
        original = self.run_study()
        extra = pd.DataFrame([dict(unit=99, year=99, outcome=100, x=1)])
        updated = self.run_study(data=pd.concat([self.data, extra], ignore_index=True))
        pd.testing.assert_frame_equal(original.paths, updated.paths)

    def test_incomplete_full_trajectory_is_not_silently_trimmed_to_att(self):
        extra = pd.DataFrame([dict(unit=1, year=11, outcome=5.0, x=1.0)])
        result = self.run_study(data=pd.concat([self.data, extra], ignore_index=True))
        self.assertEqual(result.summary.status.tolist(), ["failed"])
        self.assertIn("common trajectory", result.summary.message[0])
        self.assertTrue(result.paths.empty)

    def test_result_is_independent_of_input_mutation(self):
        result = self.run_study()
        self.base["predictors"].append("new")
        self.data.loc[:, "outcome"] = 0
        self.assertEqual(result.metadata["designs"]["baseline"]["predictors"], ["x"])
        self.assertTrue((result.get_fit().dataprep.foo.outcome != 0).any())

    def test_invalid_study_identity_raises_before_fitting(self):
        for kwargs, message in [
            ({"base_dataprep": {**self.base, "foo": self.data}}, "panel as data"),
            ({"treatment_time": np.nan}, "must not be missing"),
            ({"treatment_time": 1}, "pre-treatment period"),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(
                ValueError, message
            ):
                self.run_study(**kwargs)

    def test_baseline_overrides_are_failed_attempts(self):
        result = self.run_study([{"name": "baseline", "time_optimize_ssr": [4, 5, 6]}])
        self.assertEqual(result.summary.status.tolist(), ["failed"])
        self.assertIn("cannot contain overrides", result.summary.message[0])
        self.assertTrue(result.paths.empty)

    def test_constant_predictors_are_reported_before_solver(self):
        data = self.data.copy()
        data["x"] = 1.0
        result = self.run_study(data=data)
        self.assertEqual(result.summary.status.tolist(), ["failed"])
        self.assertIn("vary across units", result.summary.message[0])

    def test_nonfinite_solver_outputs_never_become_estimates(self):
        fit = Synth.fit

        for value, message in [(np.nan, "weights"), (1e308, "trajectory")]:
            with self.subTest(value=value):

                def invalid_fit(model, *args, **kwargs):
                    fit(model, *args, **kwargs)
                    model.W[:] = value

                with patch.object(Synth, "fit", invalid_fit):
                    result = self.run_study()
                self.assertEqual(result.summary.status.tolist(), ["failed"])
                self.assertIn(message, result.summary.message[0])
                self.assertTrue(result.paths.empty)
                with self.assertRaises(KeyError):
                    result.get_fit()
                self.assertTrue(np.isnan(result.summary.att[0]))

    def test_curve_uses_supplied_axes_and_displays_finite_effects(self):
        result = self.run_study([{"name": "bad", "predictors": ["absent"]}])
        fig, ax = plt.subplots()
        self.assertIs(result.plot(ax=ax), ax)
        self.assertEqual(len(ax.collections), 1)
        np.testing.assert_allclose(
            ax.collections[0].get_offsets(), [[0, result.summary.att[0]]]
        )
        self.assertEqual([t.get_text() for t in ax.texts], ["failed"])
        plt.close(fig)

    def test_repeated_solver_warnings_are_recorded_once_per_design(self):
        from scipy.optimize import minimize

        def failed(*args, **kwargs):
            res = minimize(*args, **kwargs)
            res.success, res.message = False, "test failure"
            return res

        display = warnings.showwarning
        with patch("pysyncon.base.minimize", side_effect=failed):
            result = self.run_study([{"name": "pool", "controls_identifier": [2, 3]}])
        self.assertIs(warnings.showwarning, display)
        self.assertEqual(result.summary.status.tolist(), ["warning", "warning"])
        self.assertFalse(result.warnings.duplicated().any())
        for name in ("baseline", "pool"):
            messages = result.warnings.query("spec_id == @name").message
            self.assertEqual(len(messages), 2)
            self.assertTrue(messages.str.contains("predictor-weight search").any())
            self.assertTrue(messages.str.contains("final donor-weight solve").any())

    def test_fit_rmse_and_predictor_weights_describe_each_design(self):
        result = self.run_study([{"name": "late", "time_optimize_ssr": [4, 5, 6]}])
        gaps = result.paths.query("spec_id == 'late'").set_index("time").gap
        late = result.summary.iloc[1]
        self.assertAlmostEqual(late.fit_rmse, np.sqrt(np.mean(gaps.loc[4:6] ** 2)))
        self.assertNotAlmostEqual(late.fit_rmse, late.pre_rmse)
        for name in ("baseline", "late"):
            model = result.get_fit(name)
            X0, _ = model.dataprep.make_covariate_mats()
            self.assertEqual(X0.index.tolist(), ["x", "special.1.outcome"])
            self.assertEqual(len(model.V), len(X0))
            self.assertAlmostEqual(sum(model.V), 1.0)

    def test_dispersion_and_curve_report_signs_order_and_warnings(self):
        result = self.run_study()
        result.summary = pd.DataFrame(
            {
                "spec_id": ["a", "b", "c", "d"],
                "att": [3.0, np.nan, -2.0, 1.0],
                "status": ["ok", "failed", "warning", "ok"],
            }
        )
        expected = dict(
            attempted=4,
            estimated=3,
            failed=1,
            with_warnings=1,
            min=-2,
            median=1,
            max=3,
            positive_share=2 / 3,
            negative_share=1 / 3,
            zero_share=0,
        )
        stats = result.dispersion()
        for key, value in expected.items():
            self.assertAlmostEqual(stats[key], value, msg=key)
        ax = result.plot()
        self.assertEqual(
            [t.get_text() for t in ax.get_xticklabels()], ["c", "d", "a", "b"]
        )
        np.testing.assert_allclose(
            [c.get_offsets()[0] for c in ax.collections], [[0, -2], [1, 1], [2, 3]]
        )
        cross, circle, other = (len(c.get_paths()[0]) for c in ax.collections)
        self.assertEqual(circle, other)
        self.assertNotEqual(cross, circle)
        plt.close(ax.figure)

    def test_failed_designs_report_their_declared_pool_size(self):
        result = self.run_study(
            [
                {"name": "duplicate", "controls_identifier": [2, 2]},
                {"name": "leaky", "time_optimize_ssr": [6, 7]},
            ],
            excluded_donors=[4],
        )
        self.assertEqual(result.summary.status.tolist(), ["failed"] * 3)
        self.assertEqual(result.summary.n_donors.tolist(), [3, 2, 3])

    def test_incomplete_trajectory_fails_before_optimization(self):
        data = self.data.copy()
        data.loc[(data.unit == 4) & (data.year == 8), "outcome"] = np.nan
        with patch.object(Synth, "fit") as fit:
            result = self.run_study(data=data)
        fit.assert_not_called()
        self.assertIn("common trajectory", result.summary.message[0])
