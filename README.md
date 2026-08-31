# SIRIUS MUSA

SIRIUS is a domain-specific library for electronic-structure calculations. This repository is Moore Threads' MUSA adaptation of SIRIUS and keeps the inherited source, examples, Python module, documentation, and verification layout.

## Project Lineage

| Field | Value |
| --- | --- |
| Upstream repository | https://github.com/electronic-structure/SIRIUS |
| Inherited source version | v7.11.1 |
| Upstream baseline commit | `b97d7ff12c4b9e314271b6e083a1f81620911187` |
| MUSA migration ref | `origin/musa-SIRIUS` |
| Publication branch | `musa-v7.11.1` |
| Primary license | BSD 3-Clause |

## MUSA Adaptation

- Adds `SIRIUS_USE_MUSA` as a GPU backend option that is mutually exclusive with CUDA and ROCm.
- Links MUSA runtime, BLAS, FFT, solver libraries, and the MUSA driver stub target through CMake.
- Extends accelerator runtime, BLAS, LAPACK, musolver, eigenproblem, and linear algebra paths for MUSA.

The repository retains upstream source structure and attribution. Non-MUSA backends and inherited documentation are kept unless a caller explicitly selects the MUSA-specific build path.

## Dependencies

- A C++20-capable compiler, CMake 3.25 or newer, MPI, and the scientific libraries required by upstream SIRIUS.
- Moore Threads MUSA SDK with `musart`, `mublas`, `mufft`, `musolver`, and MUSA driver libraries.
- Python dependencies are needed only for the inherited Python module and tooling paths.

## Build

```bash
cmake -S . -B build -DSIRIUS_USE_MUSA=ON -DSIRIUS_USE_CUDA=OFF -DSIRIUS_USE_ROCM=OFF -DMUSA_HOME=/usr/local/musa
cmake --build build
```

Adjust dependency locations, compiler choices, MPI wrappers, and installation prefixes for your local environment.

## Basic Usage

- Use SIRIUS as a library through the same application interfaces documented by upstream.
- Configure with `-DSIRIUS_USE_MUSA=ON` to select the MUSA accelerator backend.
- CUDA, ROCm, and CPU source paths are retained for inherited source completeness.

## Repository Layout

- `src/core/acc/`: accelerator runtime, BLAS, LAPACK, and MUSA solver abstractions.
- `src/core/la/`: linear algebra and eigensolver paths with MUSA conditionals.
- `python_module/`: inherited Python module sources.
- `doc/`, `examples/`, `verification/`: inherited upstream materials.

## Contributing

Keep MUSA changes scoped and reviewable, preserve upstream copyright notices, and avoid removing inherited source paths unless a future change proves they are obsolete for every retained backend.

## Attribution and License

This repository is derived from https://github.com/electronic-structure/SIRIUS. Moore Threads maintains the MUSA adaptation in this publication branch. See the root `LICENSE` file for the Moore Threads publication declaration and retained upstream license terms.
