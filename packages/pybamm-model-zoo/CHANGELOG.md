# Changelog

The model zoo has its own changelog so that zoo pull requests never touch
PyBaMM's.

## [Unreleased]

## [0.3.0] - 2026-12-18

### Changed

- `multilayer_3d_thermal`: zone temperature fields use `pybamm.FiniteVolumeUnstructured` on hexahedra instead of scikit-fem; `mesh_h` sets the in-plane cell size ([#6225](https://github.com/pybamm-team/PyBaMM/pull/6225))
- Require `pybamm>=26.12`, the first release whose `FiniteVolumeUnstructured` resolves `x_min`...`z_max` to box faces ([#6225](https://github.com/pybamm-team/PyBaMM/pull/6225))
- `multilayer_3d_thermal` no longer needs scikit-fem: its `zoo-multilayer-3d-thermal` extra is removed, and `zoo-all` is empty ([#6258](https://github.com/pybamm-team/PyBaMM/pull/6258))

### Fixed

- `dual_continuum` and `multilayer_3d_thermal` build with PyBaMM 26.12, which removed the `check_already_exists` argument of `ParameterValues.update` that 0.2.0 passed, so 0.2.0 fails to build them there ([#6191](https://github.com/pybamm-team/PyBaMM/pull/6191))

## [0.2.0] - 2026-11-25

### Added

- `dual_continuum`: the dual-continuum model of Paten et al. (2026), a DFN with a homogenised active-material balance (DC0, DC1, transient DC1t or Yang closures), closure fitting, and the `Paten2026_DC`, `Paten2026_DFN` and `Paten2026_3D_NMC` parameter sets ([#5911](https://github.com/pybamm-team/PyBaMM/pull/5911))

### Changed

- Require `pybamm[plot]` so that every model's examples and README snippets can
  plot results in a clean install ([#5926](https://github.com/pybamm-team/PyBaMM/pull/5926))

## [0.1.1] - 2026-10-14

### Fixed

- Require `pybamm[cite]` so `pybamm.print_citations()` credits a zoo model's
  authors in a clean install ([#5910](https://github.com/pybamm-team/PyBaMM/pull/5910))

## [0.1.0] - 2026-10-14

### Added

- The model zoo: per-model manifests, a registry, a ten-check contract suite, a
  template and generator, generated docs pages and status badges, and the
  `linearised_spm` reference entry ([#5727](https://github.com/pybamm-team/PyBaMM/pull/5727))
- `multilayer_3d_thermal`: a pouch cell stack resolved through its thickness into
  zones that are each PyBaMM's own SPM, SPMe, or DFN under the stack's options,
  each with its own 3D temperature field, connected in parallel or series
  ([#5815](https://github.com/pybamm-team/PyBaMM/pull/5815))
- Published to PyPI as `pybamm-model-zoo`, requiring `pybamm>=26.10.1`, with
  `pybamm_model_zoo.__version__`. `multilayer_3d_thermal` gets PyBaMM's
  finite-element meshing from a new `zoo-multilayer-3d-thermal` extra, which
  `zoo-all` includes ([#5881](https://github.com/pybamm-team/PyBaMM/pull/5881))

### Changed

- Every model shares the zoo's `pybamm>=` floor, and a model's dependencies are
  only its `zoo-<slug>` extra, read from the installed metadata: manifests no
  longer declare `pybamm_requires` or `[model.dependencies]`. A model whose extra
  is missing raises `ModelUnavailableError`, naming the `pip install` that
  provides it, from `zoo.load()` and from `pybamm_model_zoo.require()` at the
  start of the model's `__init__`, before any work
  ([#5881](https://github.com/pybamm-team/PyBaMM/pull/5881))
- In-tree models must be licensed BSD-3-Clause, enforced by a new unwaivable
  `license` contract check; the generator's `--license` option is removed ([#5862](https://github.com/pybamm-team/PyBaMM/pull/5862))
