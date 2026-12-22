Specification sensitivity
=========================

``SensitivityTest`` refits a synthetic control estimator for a declared list of designs.
The treated unit, outcome, treatment date and ATT periods stay fixed. Donor
pools, predictors, predictor aggregation windows and fitting periods can vary.
Each run uses a fresh ``Dataprep`` and estimator with the same solver settings.

Declare the registry before examining post-treatment estimates. The runner
checks that predictor and fitting windows precede treatment. Researchers must
also ensure that precomputed predictor columns contain no future information
and declare known treated or contaminated donors in ``excluded_donors``.
These checks do not establish no spillovers, no anticipation or stability of
the untreated outcome relationship.

Choosing an estimator
---------------------

Use ``SensitivityTest()`` for classical Synth. Pass another estimator class
to the constructor and supply its fit options to ``fit``. For example, pass
``PenalizedSynth`` with ``fit_options={"lambda_": 0.1}``, ``AugSynth`` with
``fit_options={"lambda_": 1.0}``, or ``RobustSynth`` with
``fit_options={"lambda_": 1.0, "sv_count": 2}``. These values illustrate
the interface. Use settings justified by your study.

AugSynth and RobustSynth require the complete pre-treatment fitting window
in this comparison. Otherwise their inferred cutoff could differ from the
study date. RobustSynth fits its low-rank approximation to donor outcomes
across the full panel, including post-treatment donors. Its policy estimate
therefore uses more information than a forecast made before treatment.
RobustSynth ignores matching covariates. PenalizedSynth uses covariates
and ignores the outcome fitting window when choosing weights. Changing
an unused input cannot test sensitivity to that input.

Proposition 99 example
----------------------

The example uses the public Proposition 99 panel distributed with
`mlsynth <https://github.com/jgreathouse9/mlsynth/blob/3dd0ce9ee0ee140c379ae487cfebedf997cc57d9/basedata/augmented_cali_long.csv>`_.
Archive the downloaded panel with the analysis. The registry below illustrates
design choices; it is not a claim that these designs have equal credibility.

.. code-block:: python

    import pandas as pd
    from pysyncon.sensitivity import SensitivityTest

    panel = pd.read_csv(
        "https://raw.githubusercontent.com/jgreathouse9/mlsynth/"
        "3dd0ce9ee0ee140c379ae487cfebedf997cc57d9/basedata/augmented_cali_long.csv"
    )
    donors = sorted(set(panel.state) - {"California"})
    base = dict(
        dependent="cigsale", unit_variable="state", time_variable="year",
        treatment_identifier="California", controls_identifier=donors,
        predictors=["p_cig"], predictors_op="mean",
        time_predictors_prior=range(1970, 1989),
        time_optimize_ssr=range(1970, 1989),
        special_predictors=[("cigsale", [1975, 1980, 1988], "mean")],
    )
    result = SensitivityTest()
    result.fit(
        data=panel, base_dataprep=base,
        specifications=[
            {"name": "baseline"},
            {"name": "short_pre", "time_optimize_ssr": range(1980, 1989)},
            {"name": "outcomes_only", "predictors": []},
        ],
        treatment_time=1989, att_periods=range(1989, 2001),
    )
    result.summary
    result.dispersion()
    ax = result.plot()

Reading the results
-------------------

``summary`` contains one row per attempt. ``pre_rmse`` uses the same complete
pre-treatment period for every design, while ``fit_rmse`` uses its fitting
window. ATT is the unweighted mean gap over the specified common ATT periods.
Use ``paths`` to inspect the observed outcome, synthetic outcome and gap.
The trajectory uses the treated unit's observed periods. Additional periods
from unrelated units do not expand it. An unchanged baseline is inserted
if absent. The original designs are stored in ``metadata["designs"]``
alongside the study's common settings in ``metadata``.

Use ``result.get_fit()`` for the baseline estimator or pass a design name.
For example, ``result.get_fit("short_pre").weights(round=None)`` gives
unrounded donor weights. A fitted Synth also exposes predictor weights
through ``V`` in the row order of its covariate matrix.

``excluded_donors`` must be a collection of IDs present in the original panel;
scalar strings and unknown IDs raise before any fit. With fixed ``custom_V``,
designs that override ``predictors`` or ``special_predictors`` fail rather than
reassigning positional predictor weights. Donor and fitting-window changes remain
available with fixed predictor weights.

Failures retain a row with missing ATT and the exception type and message.
Warnings, including solver nonconvergence, appear in ``warnings`` and mark the
summary row as ``warning``; their finite estimates remain visible. There is no
automatic fit-quality cutoff. The default curve shows all attempts and marks
failures without assigning them an effect value.
Warnings can originate from candidate solves during the predictor-weight search,
even when the final solution converges. A warning status records a computational
diagnostic, not a conclusion that the selected solution failed. Native ``Synth``
fits now emit inner and outer nonconvergence warnings as well.
Donor-solver messages distinguish predictor-weight search from the final solve.

``dispersion()`` reports the number attempted, estimated and failed alongside
the range, median, sample standard deviation and sign shares among finite
estimates, including fits with warnings. Sign shares describe the registered
designs; they are not probabilities of a causal effect. Estimate dispersion
is not a confidence interval. This varies designs for the original treated
unit and is separate from placebo inference.

Check pre-treatment prediction
------------------------------

To compare how well the same designs predict outcomes they have not fitted,
declare held-out pre-treatment windows in the original call.

.. code-block:: python

    result = SensitivityTest()
    result.fit(
        data=panel, base_dataprep=base,
        specifications=[
            {"name": "baseline"},
            {"name": "short_pre", "time_optimize_ssr": range(1980, 1989)},
        ],
        treatment_time=1989, att_periods=range(1989, 2001),
        validation_windows=[range(1984, 1989)],
        validation_max_rmse=20,
    )
    result.summary
    result.validation
    ax = result.plot_validation()
    result.dispersion(validation_only=True)

The cutoff of 20 cigarette packs per capita is illustrative, not a recommended
standard. Declare any cutoff before inspecting estimates. ``validation_pass``
flags the declared predictive criterion; every attempted design remains in the
tables and figures. Passing does not certify convergence or causal identification.

For each window, training ends before its first period. AugSynth stops
after estimating weights, before its post-treatment bias diagnostics.
RobustSynth decomposes only the training donor matrix for that fold. Predictor averages,
special predictors, scaling and predictor-weight optimization all use this
earlier history. Matching windows are intersected with that history; a required
window with no observations produces a failed fold, with no substitute predictor
or donor pool. Precomputed predictor columns must themselves be free of future
information. The actual treatment date, outcome and ATT periods remain fixed,
and the final estimator is independently refitted on its original full pre-period.

One window gives a single holdout. For rolling-origin checks, supply several
disjoint windows, for example ``[range(1980, 1984), range(1984, 1989)]``. Later
folds may train on earlier folds' validation observations. Each window must use
observed pre-treatment periods and have earlier training observations. All designs
are scored on the same periods. The pooled RMSE gives each held-out period equal
weight, including when windows have different lengths. A failed fold makes the
aggregate score unavailable; the runner never averages only successful folds.

``validation`` has one row per design and fold, with RMSE, training/validation
counts, status and any exception. The ``fold_id`` column of ``paths`` and
``warnings`` distinguishes ``policy`` from ``fold_1``, ``fold_2`` and so on.
For example, ``result.paths.query("fold_id == 'policy'")`` selects the full
policy trajectories. Each validation path contains only held-out periods.

``n_train`` counts available earlier periods. For the actual fitting window
inspect ``result.get_fit("baseline", "fold_1").dataprep.time_optimize_ssr``.
A fitted model remains available if the held-out outcomes cannot be scored.
A failed fit has no model. Fold IDs follow the chronological order stored
in ``metadata["validation_windows"]``.

``plot_validation()`` compares the final ATT with pooled validation RMSE, labels
designs and names attempts lacking either quantity. It draws a declared cutoff
without hiding other designs. This diagnoses predictive sensitivity; good
pre-treatment forecasts alone do not establish the identifying assumptions.

API
---

.. automodule:: pysyncon.sensitivity
   :members:
