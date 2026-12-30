# Contributing

## Getting started

```bash
git clone https://github.com/featrs/featrs.git
cd featrs
cargo build
cargo test
```

## Code style

- `cargo fmt` before committing
- `cargo clippy --all-targets --all-features -- -W clippy::cognitive_complexity -D warnings` must pass
- 4-space indentation, no trailing whitespace
- All public items must have doc comments (`///`)
- Module-level `//!` docs for every `.rs` file

## Adding a new transformer

1. Create a struct with `fitted: bool` and parameter fields
2. Implement `Fit<DataFrame>` (with `type Output = ()` for a transformer that fits
   in place), `Transform<DataFrame>`, and `FeatureNamesOut`, and ensure the type
   is `Send + Sync` (all required by `DataFrameTransformer`). Supervised
   transformers implement `FitSupervised<DataFrame, DataFrame>` instead of `Fit`
3. Add module docs (`//!`), struct docs (`///`), and constructor docs
4. Add tests in a `#[cfg(test)] mod tests` block
5. Register the module in the parent `mod.rs`

## Benchmarks

The `benches/` suites cover the preprocessing, pipeline, time-series, and
statistics paths with Criterion. The default profile divides every row count by
ten, so a default run stays short on a shared machine.

```bash
cargo bench                               # CI-sized shapes
FEATRS_BENCH_PROFILE=full cargo bench     # sizes from issue #21
cargo bench --bench kernel_compare        # one suite
```

Bench ids include the shape, so a CI run never compares against a full-size
baseline. To measure a change against `main`, save a baseline there first:

```bash
git switch main
cargo bench -- --save-baseline main
git switch -
cargo bench -- --baseline main
```

Keep new benchmarks at or below the existing sizes. A suite that needs minutes
belongs behind `FEATRS_BENCH_PROFILE=full`.

For a performance change, follow [docs/performance.md](docs/performance.md):
outputs must stay bit-identical, and the guide shows how to prove that and
lists the hot paths that are still open.

## Python bindings

The Python package lives in `bindings/python` (a Cargo workspace member that
plain `cargo` commands at the root skip). Build and test it with maturin:

```bash
cd bindings/python
uv venv .venv
uv pip install --python .venv/bin/python --group lint maturin pytest hypothesis \
    polars numpy pandas pyarrow scikit-learn scipy psutil
.venv/bin/maturin develop
.venv/bin/python -m pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy
```

A new core transformer should also get a Python class. The steps are in
[docs/python.md](docs/python.md#adding-a-transformer-to-the-bindings). The
contract tests fail until every public class has a test case. Python wheels
are released separately from the crate, from `py-v*` tags (see
[Versioning](docs/python.md#versioning)).

## PR process

1. Branch from `main`: `git checkout -b feat/my-feature`
2. Commit with conventional commits style (`feat:`, `fix:`, `docs:`, etc.)
3. Push and create a PR
4. CI must pass (build, clippy, fmt, test)
5. Squash-merge when approved

## Releases

Releases follow the GitHub milestones:

- **Nightly** (patch, `x.y.z`): the `Nightly release` workflow runs daily at
  03:00 UTC. If `main` has code changes since the last tag, it bumps the patch
  version, tags it, publishes to crates.io, and creates a GitHub prerelease.
  Nightlies are regular crates.io versions but are marked as prereleases on
  GitHub.
- **Minor** (`0.x.0`) and **LTS** (`x.0.0`): close the matching GitHub
  milestone, for example `v0.6.0 - Pipeline Composition & Automation` or
  `v1.0.0 - Production Readiness`. The `Milestone release` workflow bumps to
  the milestone version, tags it, publishes to crates.io, and creates the
  GitHub release.
- **Release metadata**: after a milestone release, the workflow opens a
  `chore: sync vX.Y.Z release metadata` PR. A PR opened with the repository
  token starts its CI in an approval-required state, so the workflow approves
  (or re-runs) that CI run, waits for the required checks, and merges. If the
  merge still fails, merge the PR once CI passes. The next milestone release
  refuses to run until this PR is merged, because its changelog would otherwise
  duplicate the previous release.

Milestone titles must start with a version: `v0.6.0`, `0.6.0`, `v1.0.0`, etc.
Patch milestones (`0.6.1`) are rejected; patch releases are automated
nightlies. To publish a nightly on demand, run the `Nightly release` workflow
manually; when `main` has code changes since the last tag (excluding
`Cargo.toml` version bumps, `Cargo.lock`, `CHANGELOG.md`, `*.md`, `.github/`,
`docs/`, and `bindings/`), it cuts a new patch release, and when there are no
new code changes, it still retries a missing crates.io publish or GitHub release
for the latest tag. To retry a failed milestone release, run the `Milestone release` workflow
manually with the milestone number.

Do not bump `Cargo.toml`, edit a release section by hand, or push `v*` tags
manually. The workflows use the `CARGO_REGISTRY_TOKEN` repository secret, a
crates.io API token with `publish-new` and `publish-update` scopes.
