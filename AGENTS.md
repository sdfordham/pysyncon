# AGENTS.md

Guidance for AI coding agents and contributors working on pysyncon, a Python library for synthetic control methods.

## Instruction priority

These instructions apply to all work in this repository.

If instructions conflict, follow this priority:

1. Explicit instructions from repository maintainers in the current task.
2. These repository-wide instructions.
3. General coding conventions and agent defaults.

Do not interpret an instruction to implement a feature as permission to violate the architecture, testing, or compatibility requirements documented here.

## Project overview

- Estimators: `Synth`, `AugSynth`, `PenalizedSynth`, `RobustSynth` etc. — all subclass `BaseSynth`.
- `Dataprep`: prepares panel data for fitting.
- Utilities: `PlaceboTest` (placebo inference), `HoldoutSplitter` / `CrossValidationResult` (time-series CV).
- Reference data for parity tests lives in `data/`.

## Commands

```bash
python -m pip install -r requirements-dev.txt

# Unit tests
python -m unittest discover -s tests

# Parity tests against paper reference values
python -m unittest discover -s parity_tests

# Lint
black --check .

# Documentation
sphinx-build -b html ./doc/source/ ./doc/build/
```

Supported Python is >= 3.8. Use `from __future__ import annotations` so modern annotations remain legal on Python 3.8.

## Architecture and house style

The library is built from small, single-purpose pieces. New code must follow this pattern.

1. **`BaseSynth` owns the shared estimator contract.** It is an ABC with abstract `fit()`, plus `weights()`, `summary()`, `att()`, `path_plot()` and the shared solver (`w_optimize`, `calc_loss_V`). Estimators are thin compositions of the ABC with one behaviour mixin:
   - `Synth(BaseSynth, VanillaOptimMixin)`
   - `AugSynth(BaseSynth, VanillaOptimMixin)`
   - `PenalizedSynth(BaseSynth, PenalizedOptimMixin)`
   - `RobustSynth(BaseSynth)`

   Keep one estimator per file.

2. **Utility classes follow the `PlaceboTest` idiom.** Instantiate, call `fit(...)`, then query attributes and methods (e.g. `.gaps`, `.pvalue()`, `.gaps_plot()`). Avoid large free functions that return dataclasses.

3. **Never reimplement estimator internals.** Tooling consumes the public interface — `model.att()`, `model.weights()`, `model.summary()`, `_synthetic()` — and records what each estimator reports.

   Do not:
   - Rebuild trajectories by hand (`Z0 @ W`).
   - Recompute statistics the estimator already produces.
   - Introspect `signature(SomeClass.fit)`.
   - Hardcode `Dataprep` keyword names.

   If the interface lacks something a new feature needs, extend `BaseSynth`; that is its shared home.

4. **Estimator-generic features must work with all estimators.** Where fit options differ per estimator, write a small per-estimator adapter. Never hardcode one estimator class or raise for the others.

5. **Reuse existing machinery.** Fold/CV tooling already exists (`HoldoutSplitter`, `CrossValidationResult`); extend it rather than writing a parallel implementation.

6. **Bespoke numerically stable helpers belong in one shared, tested internal module**, with a comment explaining why the naive NumPy implementation is wrong.

   Example: `np.std([1e300, 2e300])` overflows to `inf`, whereas a stable implementation returns a finite value.

   Never leave such helpers private inside a feature module where a future maintainer might simplify them back to NumPy and reintroduce the overflow.

## Working practices

- Before modifying code, inspect the relevant implementation, tests and documentation.
- Understand existing abstractions before introducing new ones.
- Prefer extending existing abstractions over introducing parallel implementations.
- Do not introduce new dependencies without a clear justification.
- Do not make unrelated refactors when implementing a specific feature or fix.
- Do not assume an API behaves a particular way without checking its implementation and tests.
- Keep changes focused and minimise unnecessary complexity.
- Preserve existing conventions unless there is a clear reason to change them.

## API compatibility

Treat existing public APIs as stable.

- Do not rename, remove or change the behaviour of public methods, arguments or return values without explicit justification.
- New optional arguments should have sensible defaults that preserve existing behaviour.
- Avoid introducing breaking changes to existing user-facing interfaces.
- Consider downstream users when changing dependencies or public interfaces.
- Document intentional API changes and their migration implications.

## Code quality

- Prefer simple, readable implementations over clever abstractions.
- Avoid premature generalisation.
- Avoid duplicated logic.
- Keep functions focused on a single responsibility.
- Do not add defensive code for impossible states without a concrete justification.
- Remove dead code rather than leaving unused compatibility layers or alternative implementations.
- Follow existing naming conventions and project formatting.

## Numerical computing

Numerical correctness is essential for a scientific computing library.

- Prefer mathematically justified implementations over implementations that merely produce plausible results.
- Consider floating-point precision, overflow, underflow, conditioning and convergence.
- Never silently suppress numerical warnings.
- Test numerical implementations against edge cases, including ill-conditioned inputs and extreme magnitudes.
- Use numerically stable algorithms where appropriate.
- Document numerical approximations, assumptions and limitations.
- Do not introduce arbitrary tolerances without mathematical or practical justification.

## How contributions should be made

### PR scope and structure

- One feature or fix per PR.
- Include unit tests in `tests/`.
- Include a Sphinx documentation page in `doc/source/` for public features.
- Include an example notebook in `examples/` for user-facing features.
- Follow NumPy-style docstrings — the house convention on every public function.
- Prefer fail-loud validation: raise specific `ValueError`s on misuse rather than silently coercing, dropping or filtering.
- In results, keep failures and warnings visible; never silently discard poor fits.
- State in the documentation what a feature is *not* (e.g. descriptive dispersion is not a confidence interval; validation does not establish identification).
- Disclose AI assistance in the PR description when it was used.

### Tests

**Tests must be machine-stable.**

Never assert exact values of rank-based statistics (e.g. placebo p-values) for units sitting near a rank boundary.

GitHub's runner fleet has heterogeneous CPUs, floating-point paths differ, and the rank can flip between machines. For example, the Basque placebo p-value flips between 4/18 and 5/18 across jobs.

- Assert tolerant invariants instead of fragile exact ranks.
- Reserve exact-rank assertions for stable, extreme cases.
- Use deterministic test data wherever possible.
- Avoid tests that depend on platform-specific floating-point behaviour.
- Parity tests compare against paper reference values using `atol`-style tolerances and are never required to be byte-exact.

### CI

- CI triggers on `pull_request` with path filters:
  - Code changes (`pysyncon/**`, `tests/**`, `parity_tests/**`, `examples/**`) trigger lint, tests, parity and codecov.
  - Workflow-only PRs do not trigger these checks.
- Merges to `main` trigger tests, parity and codecov via push.
- Keep CI green.
- Lint runs with the Black version pinned in `requirements-dev.txt`.
- Do not reformat with a different Black version.

### Forks and branches

- PRs usually come from forks.
- Maintainers cannot push to organization-owned forks (GitHub does not support maintainer edits there), so contributors must keep their branch up to date with `main` themselves — merge or rebase `main` before requesting review.
- Never force-push or rewrite `main` or shared branches.
- Rewriting your own PR branch is fine.

## Before completing a task

Before considering a task complete:

1. Run the relevant unit tests.
2. Run parity tests when numerical estimator behaviour has changed.
3. Run Black checks.
4. Check that documentation builds when documentation has changed.
5. Review the final changes for unintended modifications.
6. Report which checks were run and whether they passed.
7. Never claim tests passed unless they were actually run.
8. If a check cannot be run, explicitly explain why.

Do not consider a task complete merely because the implementation has been written. Verification is part of the task.
