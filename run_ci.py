#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from basis import build_basis, assert_s_only
from scan import make_diatomic, estimate_Re_quadratic, slug_species
from scf import rhf_scf, SCFOptions
from integrals import build_eri_tensor, contracted_eri
from ci import (
    enumerate_determinants_2e,
    ao_to_mo_1e,
    ao_to_mo_2e,
    build_h_ci_2e,
)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def slug_basis(name: str) -> str:
    out = []
    for ch in name.strip().lower():
        if ch.isalnum():
            out.append(ch)
        else:
            out.append("-")
    return "".join(out).strip("-")


def run_rhf(mol, basis_name: str, opts: SCFOptions):
    basis = build_basis(mol, basis_name)
    assert_s_only(basis)
    res = rhf_scf(mol, basis, opts)
    return basis, res


def run_fci_2e(basis, res):
    eri_ao = build_eri_tensor(basis, contracted_eri)
    h_mo = ao_to_mo_1e(res.Hcore, res.C)
    eri_mo = ao_to_mo_2e(eri_ao, res.C)
    dets = enumerate_determinants_2e(n_mo=res.C.shape[1])
    h_ci = build_h_ci_2e(dets, h_mo, eri_mo)
    evals, evecs = np.linalg.eigh(h_ci)
    return dets, evals, evecs


def main() -> None:
    ap = argparse.ArgumentParser(description="RHF scan + 2e FCI at chosen R")
    ap.add_argument("--species", default="H2", help="H2, HeH+, He2++, H-")
    ap.add_argument("--basis-list", default="STO-3G, STO-6G, 3-21G", help="Comma-separated basis list")
    ap.add_argument("--optimize-R", action="store_true", help="Optimize R via RHF scan")
    ap.add_argument("--R", type=float, default=None, help="Manual R in Angstrom (used if not optimizing)")
    ap.add_argument("--R-min", type=float, default=0.5, help="Scan min R (Angstrom)")
    ap.add_argument("--R-max", type=float, default=1.5, help="Scan max R (Angstrom)")
    ap.add_argument("--R-n", type=int, default=20, help="Number of scan points")
    ap.add_argument("--outdir", default="scan_output/ci", help="Output directory")
    args = ap.parse_args()

    outdir = ensure_dir(args.outdir)
    sp = slug_species(args.species)
    basis_list = [b.strip() for b in args.basis_list.split(",") if b.strip()]
    if not basis_list:
        raise ValueError("Empty --basis-list.")
    if args.optimize_R:
        summary_path = outdir / f"{sp}_fci_optimized_R_summary.csv"
    else:
        summary_path = outdir / f"{sp}_fci_R{args.R:.2f}A_summary.csv"
    summary_fields = [
        "species",
        "basis",
        "Rmin_grid",
        "Emin_grid",
        "Re_quad",
        "Emin_quad",
        "E_fci_elec",
        "E_fci_tot",
    ]
    with summary_path.open("w", newline="") as f:
        csv.DictWriter(f, fieldnames=summary_fields).writeheader()

    if not args.optimize_R and args.R is None:
        raise ValueError("Provide --R for manual runs or pass --optimize-R for scanning.")

    R_values = np.linspace(args.R_min, args.R_max, args.R_n)
    opts = SCFOptions(verbose=False)

    for basis_name in basis_list:
        if args.optimize_R:
            E_tot = []
            for R in R_values:
                mol, _ = make_diatomic(args.species, float(R))
                if mol.n_electrons() != 2:
                    raise ValueError("This FCI driver supports only 2-electron systems.")
                _, res = run_rhf(mol, basis_name, opts)
                E_tot.append(float(res.E_tot))

            E_tot = np.asarray(E_tot, dtype=float)
            i_min = int(np.argmin(E_tot))
            Re_quad, Emin_quad = estimate_Re_quadratic(R_values, E_tot, i_min)
            if Re_quad is None:
                Re_quad = float(R_values[i_min])
                Emin_quad = float(E_tot[i_min])
            R_used = float(Re_quad)
            Rmin_grid = float(R_values[i_min])
            Emin_grid = float(E_tot[i_min])
        else:
            R_used = float(args.R)
            Re_quad = float(args.R)
            Emin_quad = None
            Rmin_grid = float(args.R)
            Emin_grid = None

        # Run FCI at Re_quad
        mol, label = make_diatomic(args.species, float(R_used))
        basis, res = run_rhf(mol, basis_name, opts)
        dets, evals, evecs = run_fci_2e(basis, res)
        e_elec_fci = float(evals[0])
        e_tot_fci = e_elec_fci + float(res.Enuc)

        # Per-basis detailed FCI dump
        basis_slug = slug_basis(basis_name)
        detail_path = outdir / f"{sp}_{basis_slug}_fci_details.json"
        detail = {
            "species": args.species,
            "basis": basis_name,
            "label": label,
            "Rmin_grid": Rmin_grid,
            "Emin_grid": Emin_grid,
            "Re_quad": float(Re_quad),
            "Emin_quad": Emin_quad,
            "E_rhf_tot": float(res.E_tot),
            "E_fci_elec": float(e_elec_fci),
            "E_fci_tot": float(e_tot_fci),
            "determinants": [list(d) for d in dets],
            "eigenvalues_elec": [float(v) for v in evals],
            "ground_state_coeffs": [float(c) for c in evecs[:, 0]],
        }
        detail_path.write_text(json.dumps(detail, indent=2))

        # Summary row
        with summary_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=summary_fields)
            w.writerow(
                {
                    "species": args.species,
                    "basis": basis_name,
                    "Rmin_grid": Rmin_grid,
                    "Emin_grid": Emin_grid,
                    "Re_quad": float(Re_quad),
                    "Emin_quad": Emin_quad,
                    "E_fci_elec": float(e_elec_fci),
                    "E_fci_tot": float(e_tot_fci),
                }
            )

    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
