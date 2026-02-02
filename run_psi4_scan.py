#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np

import psi4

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


def normalize_species(name: str) -> str:
    return name.strip().lower().replace(" ", "")


def geometry_for(species: str, r_angstrom: Optional[float]) -> psi4.core.Molecule:
    sp = normalize_species(species)
    if sp in {"h2", "h_2"}:
        if r_angstrom is None:
            raise ValueError("H2 requires an R value.")
        geom = f"""
        0 1
        H 0.0 0.0 0.0
        H 0.0 0.0 {r_angstrom}
        units angstrom
        """
    elif sp in {"heh+", "hehplus", "heh"}:
        if r_angstrom is None:
            raise ValueError("HeH+ requires an R value.")
        geom = f"""
        1 1
        He 0.0 0.0 0.0
        H  0.0 0.0 {r_angstrom}
        units angstrom
        """
    elif sp in {"he2++", "he2+2", "he2^2+", "he2_2+"}:
        if r_angstrom is None:
            raise ValueError("He2++ requires an R value.")
        geom = f"""
        2 1
        He 0.0 0.0 0.0
        He 0.0 0.0 {r_angstrom}
        units angstrom
        """
    elif sp in {"h-", "hminus", "hm"}:
        geom = """
        -1 1
        H 0.0 0.0 0.0
        units angstrom
        """
    else:
        raise ValueError(f"Unsupported species '{species}'.")
    return psi4.geometry(geom)


def geometry_for_opt(species: str, r_init: float) -> psi4.core.Molecule:
    sp = normalize_species(species)
    if sp in {"h2", "h_2"}:
        geom = f"""
        0 1
        H
        H 1 R
        units angstrom
        R = {r_init}
        """
    elif sp in {"heh+", "hehplus", "heh"}:
        geom = f"""
        1 1
        He
        H 1 R
        units angstrom
        R = {r_init}
        """
    elif sp in {"he2++", "he2+2", "he2^2+", "he2_2+"}:
        geom = f"""
        2 1
        He
        He 1 R
        units angstrom
        R = {r_init}
        """
    else:
        raise ValueError(f"Unsupported species '{species}' for optimization.")
    return psi4.geometry(geom)


def compute_energy(method: str, mol: psi4.core.Molecule, basis: str) -> float:
    psi4.core.clean_options()
    psi4.core.clean()
    psi4.set_options(
        {
            "basis": basis,
            "reference": "rhf",
        }
    )
    return float(psi4.energy(method, molecule=mol))

def optimize_method(
    species: str,
    basis: str,
    method: str,
    r_init: float,
) -> Tuple[float, float]:
    psi4.core.clean_options()
    psi4.core.clean()
    psi4.set_options(
        {
            "basis": basis,
            "reference": "rhf",
        }
    )
    mol = geometry_for_opt(species, r_init)
    energy = float(psi4.optimize(method, molecule=mol))
    geom_bohr = np.array(mol.geometry())
    r_bohr = float(np.linalg.norm(geom_bohr[0] - geom_bohr[1]))
    r_angstrom = float(r_bohr * psi4.constants.bohr2angstroms)
    return r_angstrom, energy


def scan_method(
    species: str,
    basis: str,
    method: str,
    r_values: Iterable[float],
    outdir: Path,
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    r_list: List[float] = []
    e_list: List[float] = []
    for r in r_values:
        mol = geometry_for(species, r)
        try:
            energy = compute_energy(method, mol, basis)
        except Exception as exc:
            print(
                f"Warning: {species} {basis} {method} failed at R={r:.6f}A: {exc}",
                file=sys.stderr,
            )
            energy = float("nan")
        r_list.append(float(r))
        e_list.append(float(energy))

    r_arr = np.asarray(r_list, dtype=float)
    e_arr = np.asarray(e_list, dtype=float)
    finite_mask = np.isfinite(e_arr)
    if not np.any(finite_mask):
        raise RuntimeError(f"All energies failed for {species} {basis} {method}.")
    e_finite = e_arr[finite_mask]
    r_finite = r_arr[finite_mask]
    i_min = int(np.argmin(e_finite))
    r_min_grid = float(r_finite[i_min])
    e_min_grid = float(e_finite[i_min])
    r_eq, e_eq = optimize_method(species, basis, method, r_min_grid)

    detail_path = outdir / f"{normalize_species(species)}_{slug_basis(basis)}_{method}_scan.csv"
    with detail_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["R_angstrom", "E_tot"])
        w.writeheader()
        for r_val, e_val in zip(r_list, e_list):
            w.writerow({"R_angstrom": f"{r_val:.8f}", "E_tot": f"{e_val:.12f}"})

    return r_min_grid, e_min_grid, r_eq, e_eq


def single_point_method(
    species: str,
    basis: str,
    method: str,
) -> Tuple[float, float, Optional[float], Optional[float]]:
    mol = geometry_for(species, None)
    try:
        energy = compute_energy(method, mol, basis)
    except Exception as exc:
        print(
            f"Warning: {species} {basis} {method} failed: {exc}",
            file=sys.stderr,
        )
        energy = float("nan")
    return 0.0, float(energy), None, None


def main() -> None:
    ap = argparse.ArgumentParser(description="Psi4 RHF/FCI scans for small systems.")
    ap.add_argument(
        "--species-list",
        default="H2, HeH+, He2++, H-",
        help="Comma-separated species list.",
    )
    ap.add_argument(
        "--basis-list",
        default="STO-3G, STO-6G, 3-21G",
        help="Comma-separated basis list.",
    )
    ap.add_argument("--r-min", type=float, default=0.5, help="Minimum R (angstrom).")
    ap.add_argument("--r-max", type=float, default=1.5, help="Maximum R (angstrom).")
    ap.add_argument("--r-n", type=int, default=21, help="Number of R points.")
    ap.add_argument("--outdir", default="scan_output/psi4", help="Output directory.")
    args = ap.parse_args()

    species_list = [s.strip() for s in args.species_list.split(",") if s.strip()]
    basis_list = [b.strip() for b in args.basis_list.split(",") if b.strip()]
    if not species_list:
        raise ValueError("Empty --species-list.")
    if not basis_list:
        raise ValueError("Empty --basis-list.")

    outdir = ensure_dir(args.outdir)
    summary_path = outdir / "psi4_scan_summary.csv"
    summary_fields = [
        "species",
        "basis",
        "method",
        "Rmin_grid",
        "Emin_grid",
        "Re_quad",
        "Emin_quad",
    ]
    with summary_path.open("w", newline="") as f:
        csv.DictWriter(f, fieldnames=summary_fields).writeheader()

    r_values = np.linspace(args.r_min, args.r_max, args.r_n)
    methods = [("scf", "RHF"), ("fci", "FCI")]

    for species in species_list:
        for basis in basis_list:
            for method_name, method_label in methods:
                if normalize_species(species) in {"h-", "hminus", "hm"}:
                    r_min, e_min, r_eq, e_eq = single_point_method(species, basis, method_name)
                else:
                    r_min, e_min, r_eq, e_eq = scan_method(
                        species,
                        basis,
                        method_name,
                        r_values,
                        outdir,
                    )
                with summary_path.open("a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=summary_fields)
                    w.writerow(
                        {
                            "species": species,
                            "basis": basis,
                            "method": method_label,
                            "Rmin_grid": r_min,
                            "Emin_grid": e_min,
                            "Re_quad": r_eq,
                            "Emin_quad": e_eq,
                        }
                    )

    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
