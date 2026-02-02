# RHF from scratch (educational)

Restricted Hartree-Fock implementation using Gaussian basis functions. This repo focuses on
core RHF building blocks, a small 2-electron FCI driver, and simple scan utilities for
diatomic systems.

## What is implemented
- Basis parsing from bundled BSE-style JSON (STO-3G/6G and 3/6-21G in `data/`)
- s-type Gaussian integrals: overlap, kinetic, nuclear attraction, ERI tensor with symmetry
- RHF SCF loop for closed-shell molecules (s-only basis support)
- 2-electron FCI driver in `ci.py` (AO->MO transform + CI Hamiltonian)
- Geometry scan scripts for diatomics (RHF and RHF+FCI)
- Optional Psi4 scan script for comparison/benchmarking
- Basic pytest checks for basis loading and integral sanity

## Current limitations
- Only s-type basis functions are supported (p/d shells are ignored)
- FCI is limited to 2-electron systems
- No analytic gradients or optimizers; scans are grid-based
- Minimal test coverage (sanity checks only)

## Quick usage
- RHF example (H2): `python main.py`
- RHF scan: `python scan.py --species H2 --basis STO-3G`
- RHF + 2e FCI: `python run_ci.py --species H2 --optimize-R`
- RHF + 2e FCI scan: `python run_ci_scan.py --species H2 --basis STO-3G`
- Psi4 comparison scan (requires `psi4`): `python run_psi4_scan.py --species H2 --basis-list STO-3G`

## Tests
- `pytest -q`
