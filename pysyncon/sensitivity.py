"""Descriptive sensitivity to a prespecified registry of research designs."""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from copy import copy, deepcopy
from typing import Any, Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ._statistics import _median, _rms, _std
from .augsynth import AugSynth
from .base import BaseSynth
from .dataprep import Dataprep
from .penalized import PenalizedSynth
from .robust import RobustSynth
from .synth import Synth
from .utils import HoldoutSplitter


@contextmanager
def _attempt(row, messages, *key):
    """Record a failed attempt or a successful estimate with distinct warnings.

    A solver can repeat one warning at every objective evaluation, so keeping
    every instance grows with the length of the search.
    """
    seen = {}

    def record(message, category, *args, **kwargs):
        seen[(category.__name__, str(message))] = None

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = record
        try:
            yield
        except Exception as exc:
            row.update(
                status="failed", exception_type=type(exc).__name__, message=str(exc)
            )
        else:
            row["status"] = "warning" if seen else "ok"
        messages.extend((*key, k, msg) for k, msg in seen)


def _periods(values, available, name, treatment_time=None):
    values = list(values)
    if not values or len(set(values)) != len(values):
        raise ValueError(f"{name} must contain nonempty, unique periods.")
    if not set(values).issubset(available):
        raise ValueError(f"{name} contains periods absent from the panel.")
    if treatment_time is not None and any(t >= treatment_time for t in values):
        raise ValueError(f"{name} must use strictly pre-treatment information.")
    return values


class SensitivityTest:
    """Compare prespecified designs for the same treated unit.

    Parameters
    ----------
    estimator : type, optional
        A BaseSynth subclass with a no-argument constructor. Defaults to Synth.

    Notes
    -----
    Call fit before reading summary, paths, warnings and metadata.
    Use get_fit to inspect a fitted estimator and its unrounded weights.
    """

    def __init__(self, estimator=Synth):
        if not isinstance(estimator, type) or not issubclass(estimator, BaseSynth):
            raise ValueError("estimator must be a BaseSynth class.")
        self.estimator = estimator

    def fit(
        self,
        data: pd.DataFrame,
        base_dataprep: dict,
        specifications: Iterable[dict],
        treatment_time: Any,
        att_periods: Iterable,
        fit_options: Optional[dict] = None,
        excluded_donors: Iterable = (),
        validation_windows: Optional[Iterable[Iterable]] = None,
        validation_max_rmse: Optional[float] = None,
    ) -> None:
        """Refit the selected estimator over explicitly declared design overrides.

        Parameters
        ----------
        data : pandas.DataFrame
            Original panel. Each fit gets a copy of its selected observations.
        base_dataprep : dict
            Arguments to :class:`Dataprep`, excluding ``foo``.
        specifications : iterable of dict
            Each entry has a unique ``name`` and overrides for donor pool,
            predictors, aggregation operations/windows or fitting periods. All
            other overrides fail that design. An unchanged ``baseline`` is added
            first when absent. The name ``baseline`` is reserved for that design.
        treatment_time : scalar
            First treated period. All fitting and predictor periods must precede it.
        att_periods : iterable
            Fixed, nonempty, unique observed periods on or after treatment.
        fit_options : dict, optional
            Fixed estimator-specific fit options. Matrix inputs
            cannot be supplied through this argument. With ``custom_V``, overrides
            of predictors or special_predictors fail to prevent positional weights
            from being reassigned to different matching variables.
        excluded_donors : iterable
            Collection of known unit IDs, not a scalar string. Unknown IDs raise
            before fitting. Any pool containing an excluded unit fails.
            Eligibility beyond this declared list is the researcher's responsibility.
        validation_windows : iterable of iterables, optional
            Disjoint observed pre-treatment periods to predict. Each fold trains
            strictly before its first period, intersecting every matching window
            with that training history. Empty required windows fail the fold.
            Windows are ordered chronologically and labelled fold_1, fold_2, etc.
        validation_max_rmse : float, optional
            Finite nonnegative cutoff declared before fitting. Adds validation_pass
            to summary; it never removes designs or changes final fits.

        Notes
        -----
        Declare designs before inspecting post-treatment estimates. Dispersion is
        descriptive and does not form a confidence interval. Precomputed predictor
        columns must themselves have been constructed without future information.
        Missing or nonfinite outcomes anywhere on the common trajectory fail a
        design; they never shorten its ATT period. Poor fit is never filtered out.
        Validation RMSE pools all held-out squared gaps, giving each declared
        period equal weight. Every fold must succeed for an aggregate score.
        The final ATT is refitted on the original full pre-treatment design.
        """
        baseline = deepcopy(base_dataprep)
        if "foo" in baseline:
            raise ValueError("Pass the panel as data, not base_dataprep['foo'].")
        options = deepcopy(fit_options or {})
        if set(options).intersection({"X0", "X1", "Z0", "Z1", "dataprep"}):
            raise ValueError("fit_options cannot override the design or panel.")
        unit, time = baseline["unit_variable"], baseline["time_variable"]
        treated = baseline["treatment_identifier"]
        treated = treated if isinstance(treated, (list, tuple)) else [treated]
        if len(treated) != 1:
            raise ValueError("Exactly one treated unit is required.")
        available = sorted(data.loc[data[unit].isin(treated), time].dropna().unique())
        if pd.isna(treatment_time):
            raise ValueError("treatment_time must not be missing.")
        post = _periods(att_periods, available, "att_periods")
        if any(t < treatment_time for t in post):
            raise ValueError("att_periods must be on or after treatment_time.")
        pre = [t for t in available if t < treatment_time]
        if not pre:
            raise ValueError("At least one pre-treatment period is required.")
        if isinstance(excluded_donors, (str, bytes)):
            raise ValueError("excluded_donors must be a collection of known unit IDs.")
        excluded = tuple(excluded_donors)
        if not set(excluded).issubset(data[unit].unique()):
            raise ValueError("excluded_donors contains unit IDs absent from the panel.")
        specs = deepcopy(list(specifications))
        names = [spec["name"] for spec in specs]
        if any(not isinstance(n, str) or not n for n in names) or len(
            set(names)
        ) != len(names):
            raise ValueError("Specification names must be unique nonempty strings.")
        if "baseline" not in names:
            specs.insert(0, {"name": "baseline"})
        registry = {
            spec["name"]: {
                **deepcopy(baseline),
                **{k: v for k, v in spec.items() if k != "name"},
            }
            for spec in specs
        }
        splits = HoldoutSplitter.rolling(pre, validation_windows)
        windows = [window for _, window in splits]
        if validation_max_rmse is not None:
            if (
                not windows
                or not np.isfinite(validation_max_rmse)
                or validation_max_rmse < 0
            ):
                raise ValueError(
                    "validation_max_rmse needs validation_windows and a finite "
                    "nonnegative limit."
                )
        self.metadata = dict(
            designs=registry,
            periods=available,
            treatment_time=treatment_time,
            att_periods=post,
            pre_periods=pre,
            fit_options=options,
            excluded_donors=excluded,
            estimator=f"{self.estimator.__module__}.{self.estimator.__name__}",
            validation_windows=windows,
            validation_max_rmse=validation_max_rmse,
        )
        self._run(data, specs, splits)
        if windows:
            self._score(validation_max_rmse)

    def _prepare_design(self, spec, cfg):
        available = self.metadata["periods"]
        treatment_time = self.metadata["treatment_time"]
        excluded = self.metadata["excluded_donors"]
        options = self.metadata["fit_options"]
        if set(spec) - Dataprep._DESIGN_FIELDS - {"name"}:
            raise ValueError(
                "Only design fields may vary. Study and solver settings are fixed."
            )
        if spec["name"] == "baseline" and len(spec) != 1:
            raise ValueError("The baseline specification cannot contain overrides.")
        if options.get("custom_V") is not None and set(spec).intersection(
            {"predictors", "special_predictors"}
        ):
            raise ValueError(
                "custom_V requires fixed predictors and special_predictors."
            )
        donors = list(cfg["controls_identifier"])
        if not donors or len(set(donors)) != len(donors):
            raise ValueError("Donor pool must be nonempty and unique.")
        if set(donors).intersection(excluded):
            raise ValueError(
                "Donor pool contains a declared treated or contaminated donor."
            )
        cfg["controls_identifier"] = sorted(donors)
        for field in ("time_predictors_prior", "time_optimize_ssr"):
            cfg[field] = _periods(cfg[field], available, field, treatment_time)
        cfg["special_predictors"] = [
            (
                predictor,
                _periods(periods, available, "special_predictors", treatment_time),
                op,
            )
            for predictor, periods, op in (cfg.get("special_predictors") or [])
        ] or None
        if issubclass(self.estimator, (AugSynth, RobustSynth)):
            if sorted(cfg["time_optimize_ssr"]) != self.metadata["pre_periods"]:
                raise ValueError(
                    "This estimator requires the full pre-treatment history."
                )
            cfg["time_optimize_ssr"] = self.metadata["pre_periods"].copy()

    def get_fit(self, spec_id="baseline", fold_id="policy"):
        """Return the native model for an estimated design.

        Parameters
        ----------
        spec_id : str
            Registered design name.
        fold_id : str
            Use "policy" for the final estimate or a fold such as "fold_1".

        Returns
        -------
        BaseSynth
            The fitted estimator. Use weights(round=None) for full precision.

        Raises
        ------
        KeyError
            If no model is available for the requested fit.
        """
        return self._fits[spec_id, fold_id]

    def _fit_design(self, data, cfg, split):
        # Unrelated units may have extra years that a full-panel estimator would use.
        unit, time = cfg["unit_variable"], cfg["time_variable"]
        ids = list(cfg["controls_identifier"])
        treated = cfg["treatment_identifier"]
        ids.extend(treated if isinstance(treated, (list, tuple)) else [treated])
        periods = self.metadata["periods"]
        if split:
            train, window = split
            self._truncate(cfg, window[0])
            periods = train + window
        panel = data.loc[data[unit].isin(ids) & data[time].isin(periods)]
        training = panel.loc[panel[time].isin(train)] if split else panel
        dp = Dataprep(foo=training.copy(), **cfg)
        options = deepcopy(self.metadata["fit_options"])
        model = self.estimator()
        if isinstance(model, (Synth, PenalizedSynth)):
            X0, X1 = dp.make_covariate_mats()
            if X0.empty or not np.isfinite(np.column_stack([X0, X1])).all():
                raise ValueError("Matching predictors must be nonempty and finite.")
            if (pd.concat([X0, X1], axis=1).std(axis=1) == 0).any():
                raise ValueError("Matching predictors must vary across units.")
        # Only the scoring copy can access held-out observations.
        scoring = copy(dp)
        scoring.foo = panel
        Z0, Z1 = scoring.make_outcome_mats(time_period=periods)
        Z0, Z1 = Z0.reindex(periods), Z1.reindex(periods)
        if split:
            fit_periods = dp.time_optimize_ssr
            self._check_outcomes(Z0.loc[fit_periods], Z1.loc[fit_periods])
        else:
            self._check_outcomes(Z0, Z1)
        if split and isinstance(model, AugSynth):
            model._fit(dataprep=dp, weights_only=True, **options)
        else:
            model.fit(dataprep=dp, **options)
        if not np.isfinite(model.weights(round=None)).all() or (
            getattr(model, "V", None) is not None and not np.isfinite(model.V).all()
        ):
            raise ValueError("Estimator returned nonfinite weights.")
        return model, Z0, Z1

    @staticmethod
    def _check_outcomes(Z0, Z1):
        if not np.isfinite(np.column_stack([Z0, Z1])).all():
            raise ValueError(
                "All common trajectory periods require finite observed outcomes."
            )

    @staticmethod
    def _trajectory(model, Z0, observed):
        # Custom estimators may define gaps differently from BaseSynth.
        if type(model)._gaps is BaseSynth._gaps:
            synthetic, gap = model._path_and_gaps(Z0, observed)
        else:
            synthetic = model._synthetic(Z0=Z0)
            gap = model._gaps(Z0=Z0, Z1=observed)
        if not np.isfinite(gap).all() or not np.isfinite(synthetic).all():
            raise ValueError("Estimator returned a nonfinite trajectory.")
        return pd.DataFrame(
            dict(time=observed.index, observed=observed, synthetic=synthetic, gap=gap)
        )

    def _policy_stats(self, model, gap):
        post = self.metadata["att_periods"]
        if type(model).att is BaseSynth.att and type(model)._gaps is BaseSynth._gaps:
            att = model._att_from_gaps(gap.loc[post])["att"]
        else:
            att = model.att(time_period=post)["att"]
        stats = dict(
            att=att,
            pre_rmse=_rms(gap.loc[self.metadata["pre_periods"]]),
            fit_rmse=_rms(gap.loc[model.dataprep.time_optimize_ssr]),
        )
        if not all(np.isfinite(x) for x in stats.values()):
            raise ValueError("Estimator returned nonfinite summary statistics.")
        return stats

    def _run(self, data, specs, splits):
        rows, folds, paths, messages = [], [], [], []
        self._fits = {}
        for spec in specs:
            name = spec["name"]
            common = dict(status="failed", exception_type=None, message=None)
            policy = dict(
                spec_id=name,
                att=np.nan,
                pre_rmse=np.nan,
                fit_rmse=np.nan,
                n_donors=np.nan,
                **common,
            )
            rows.append(policy)
            cfg = deepcopy(self.metadata["designs"][name])
            try:
                policy["n_donors"] = len(cfg["controls_identifier"])
                self._prepare_design(spec, cfg)
            except Exception as exc:
                common.update(exception_type=type(exc).__name__, message=str(exc))
                policy.update(common)

            for number, split in enumerate([None, *splits]):
                fold = f"fold_{number}" if split else "policy"
                result = policy
                if split:
                    train, window = split
                    result = dict(
                        spec_id=name,
                        **common,
                        fold_id=fold,
                        rmse=np.nan,
                        n_train=len(train),
                        n_validation=len(window),
                    )
                    folds.append(result)
                if common["exception_type"]:
                    continue
                with _attempt(result, messages, name, fold):
                    path = self._evaluate(
                        data, deepcopy(cfg), split, (name, fold), result
                    )
                    paths.extend(
                        (name, fold, *r)
                        for r in path.itertuples(index=False, name=None)
                    )

        keys = ["spec_id", "fold_id"]
        self.summary = pd.DataFrame(rows)
        self.validation = pd.DataFrame(
            folds,
            columns=keys
            + [
                "rmse",
                "n_train",
                "n_validation",
                "status",
                "exception_type",
                "message",
            ],
        )
        self.paths = pd.DataFrame(
            paths, columns=keys + ["time", "observed", "synthetic", "gap"]
        )
        self.warnings = pd.DataFrame(
            messages, columns=keys + ["warning_type", "message"]
        )

    def _evaluate(self, data, cfg, split, key, result):
        model, Z0, Z1 = self._fit_design(data, cfg, split)
        if split:
            # Keep a successful fit even if scoring the holdout fails.
            self._fits[key] = model
            self._check_outcomes(Z0, Z1)
        path = self._trajectory(model, Z0, Z1)
        if split:
            path = path.loc[split[1]]
            result["rmse"] = _rms(path.gap)
        else:
            result.update(self._policy_stats(model, path.gap))
            self._fits[key] = model
        return path

    @staticmethod
    def _truncate(cfg, cutoff):
        for key in ("time_predictors_prior", "time_optimize_ssr"):
            cfg[key] = [t for t in cfg[key] if t < cutoff]
        specials = [
            (p, [t for t in periods if t < cutoff], op)
            for p, periods, op in cfg["special_predictors"] or []
        ]
        cfg["special_predictors"] = specials or None
        if (
            not cfg["time_predictors_prior"]
            or not cfg["time_optimize_ssr"]
            or any(not ts for _, ts, _ in specials)
        ):
            raise ValueError("A required training window is empty.")

    def _score(self, validation_max_rmse):
        summary = self.summary
        status = self.validation.groupby("spec_id").status
        priority = {"ok": 0, "warning": 1, "failed": 2}
        worst = status.agg(lambda values: max(values, key=priority.get))
        held_out = self.paths.loc[self.paths.fold_id != "policy"]
        pooled = held_out.groupby("spec_id").gap.agg(_rms)
        summary["validation_rmse"] = summary.spec_id.map(pooled).astype(float)
        summary["validation_status"] = summary.spec_id.map(worst)
        summary.loc[summary.validation_status == "failed", "validation_rmse"] = np.nan
        if validation_max_rmse is not None:
            summary["validation_pass"] = summary.validation_rmse <= validation_max_rmse

    def dispersion(self, validation_only=False) -> pd.Series:
        """Describe finite estimates; sign shares are not causal probabilities.

        Estimates from warning-bearing fits are included. Failure and warning
        counts accompany the denominator used for all descriptive shares.
        Standard deviation is NaN when fewer than two estimates are finite or
        its value exceeds the floating-point range.
        Set ``validation_only=True`` to summarize the subset passing the
        validation_max_rmse declared before fitting. Complete results remain
        in the original tables.
        """
        table = self.summary
        if validation_only:
            if self.metadata.get("validation_max_rmse") is None:
                raise ValueError(
                    "Set validation_max_rmse before fitting to select a subset."
                )
            table = table.loc[table.validation_pass]
        effects = table.loc[np.isfinite(table["att"]), "att"]
        return pd.Series(
            {
                "attempted": len(table),
                "estimated": len(effects),
                "failed": (table["status"] == "failed").sum(),
                "with_warnings": (table["status"] == "warning").sum(),
                "min": effects.min(),
                "median": _median(effects),
                "max": effects.max(),
                "std": _std(effects),
                "positive_share": (effects > 0).mean() if len(effects) else np.nan,
                "negative_share": (effects < 0).mean() if len(effects) else np.nan,
                "zero_share": (effects == 0).mean() if len(effects) else np.nan,
            }
        )

    def plot(self, ax=None):
        """Return a specification-curve Axes showing every attempted design.

        Finite estimates are ordered by ATT. Failed designs occupy labelled
        positions at the end, with text in axes coordinates and no effect value.
        """
        owns_axes = ax is None
        if owns_axes:
            _, ax = plt.subplots()
        ordered = self.summary.sort_values("att", kind="stable", na_position="last")
        for position, row in enumerate(ordered.itertuples()):
            if row.status == "failed":
                ax.text(
                    position,
                    0.02,
                    "failed",
                    rotation=90,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                )
            else:
                ax.scatter(
                    position, row.att, marker="x" if row.status == "warning" else "o"
                )
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set_xticks(range(len(ordered)))
        ax.set_xticklabels(ordered.spec_id, rotation=90)
        ax.set_ylabel("ATT")
        ax.set_xlabel("Specification (x: fit with warnings; failed: no estimate)")
        if owns_axes:
            ax.figure.tight_layout()
        return ax

    def plot_validation(self, ax=None):
        """Plot ATT against pooled held-out RMSE, labelling every design.

        Attempts without both quantities are named in the plot margin. A
        declared validation_max_rmse is drawn without removing other designs.
        """
        if not self.metadata.get("validation_windows"):
            raise ValueError("Declare validation_windows before fitting.")
        owns_axes = ax is None
        if owns_axes:
            _, ax = plt.subplots()
        table = self.summary
        finite = np.isfinite(table.att) & np.isfinite(table.validation_rmse)
        shown = table.loc[finite]
        for position, row in enumerate(shown.itertuples()):
            warning = row.status == "warning" or row.validation_status == "warning"
            ax.scatter(row.validation_rmse, row.att, marker="x" if warning else "o")
            ax.annotate(
                row.spec_id,
                (row.validation_rmse, row.att),
                xytext=(5, 8 if position % 2 == 0 else 22),
                textcoords="offset points",
            )
        missing = table.loc[~finite, "spec_id"].tolist()
        if missing:
            ax.text(
                0,
                1.02,
                "ATT or validation unavailable: " + ", ".join(missing),
                transform=ax.transAxes,
                va="bottom",
                wrap=True,
            )
        limit = self.metadata.get("validation_max_rmse")
        if limit is not None:
            ax.axvline(limit, color="grey", linestyle="--")
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set_xlabel("Pre-treatment validation RMSE")
        ax.set_ylabel("ATT")
        if owns_axes:
            ax.figure.tight_layout()
        return ax
