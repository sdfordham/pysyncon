# GitHub Copilot Instructions

Before making changes to this repository, read and follow the repository-wide coding guidelines in [`AGENTS.md`](../AGENTS.md).

These guidelines apply to all code generation, modifications, refactoring, testing, and documentation.

In particular:

- Follow the established architecture and coding conventions.
- Preserve public API compatibility.
- Ensure estimator-generic features support all four estimators.
- Prioritise numerical correctness and stability.
- Write machine-stable tests.
- Reuse existing functionality rather than introducing parallel implementations.
- Run relevant tests and lint checks before completing changes.

`AGENTS.md` is the canonical source of truth. If these instructions and `AGENTS.md` appear to conflict, follow `AGENTS.md`.
