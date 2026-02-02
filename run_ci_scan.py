#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from basis import build_basis, assert_s_only
from scan import make_diatomic, slug_species
from scf import rhf_scf, SCFOptions
from integrals import build_eri_tensor, contracted_eri
from ci import (
    enumerate_determinants_2e,
    ao_to_mo_1e,
    ao_to_mo_2e,
    build_h_ci_2e,
    fci_energy_2e,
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


def run_fci_2e(basis, res):
    eri_ao = build_eri_tensor(basis, contracted_eri)
    h_mo = ao_to_mo_1e(res.Hcore, res.C)
    eri_mo = ao_to_mo_2e(eri_ao, res.C)
    dets = enumerate_determinants_2e(n_mo=res.C.shape[1])
    h_ci = build_h_ci_2e(dets, h_mo, eri_mo)
    e_elec_fci, _ = fci_energy_2e(h_ci)
    e_tot_fci = e_elec_fci + float(res.Enuc)
    return float(e_tot_fci)


def main() -> None:
    ap = argparse.ArgumentParser(description="RHF + 2e FCI scan over R.")
    ap.add_argument("--species", default="H2", help="H2, HeH+, He2++, H-")
    ap.add_argument("--basis", default="STO-3G", help="Basis set name")
    ap.add_argument("--R-min", type=float, default=0.5, help="Scan min R (Angstrom)")
    ap.add_argument("--R-max", type=float, default=1.5, help="Scan max R (Angstrom)")
    ap.add_argument("--R-n", type=int, default=21, help="Number of scan points")
    ap.add_argument("--outdir", default="scan_output/ci", help="Output directory")
    args = ap.parse_args()

    outdir = ensure_dir(args.outdir)
    sp = slug_species(args.species)
    basis_slug = slug_basis(args.basis)
    csv_path = outdir / f"{sp}_{basis_slug}_fci_scan.csv"

    r_values = np.linspace(args.R_min, args.R_max, args.R_n)
    opts = SCFOptions(verbose=False)

    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["R_angstrom", "E_rhf_tot", "E_fci_tot"])
        w.writeheader()

        for r in r_values:
            mol, _ = make_diatomic(args.species, float(r))
            if mol.n_electrons() != 2:
                raise ValueError("This scan supports only 2-electron systems.")

            basis = build_basis(mol, args.basis)
            assert_s_only(basis)
            res = rhf_scf(mol, basis, opts)
            e_fci_tot = run_fci_2e(basis, res)

            w.writerow(
                {
                    "R_angstrom": f"{float(r):.8f}",
                    "E_rhf_tot": f"{float(res.E_tot):.12f}",
                    "E_fci_tot": f"{float(e_fci_tot):.12f}",
                }
            )

    print(f"Saved scan to {csv_path}")


if __name__ == "__main__":
    main()
