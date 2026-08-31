# SIRIUS MUSA Integration Notes

## Scope

The MUSA integration adds a Moore Threads accelerator backend to SIRIUS while preserving the existing CPU, CUDA, and ROCm source layout.

## Source Lineage

- Upstream repository: https://github.com/electronic-structure/SIRIUS
- Inherited source version: v7.11.1
- Upstream baseline commit: `b97d7ff12c4b9e314271b6e083a1f81620911187`
- MUSA migration ref: `origin/musa-SIRIUS`

## Build Integration

CMake accepts `SIRIUS_USE_MUSA=ON`, requires MUSAToolkit, links MUSA runtime, BLAS, FFT, and solver libraries, and defines `SIRIUS_MUSA` for the selected build.

## MUSA Runtime Mapping

The accelerator abstraction maps runtime, BLAS, LAPACK, and solver calls to MUSA and musolver while keeping SIRIUS application-facing APIs unchanged.

## Retained Source Structure

- `src/core/acc/`: accelerator runtime, BLAS, LAPACK, and MUSA solver abstractions.
- `src/core/la/`: linear algebra and eigensolver paths with MUSA conditionals.
- `python_module/`: inherited Python module sources.
- `doc/`, `examples/`, `verification/`: inherited upstream materials.

## Maintenance Guidance

Keep the MUSA backend aligned with upstream interfaces, preserve non-MUSA backends, and keep license and notice files for retained source components intact.
