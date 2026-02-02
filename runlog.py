from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from datetime import datetime, timezone
import json
from typing import Any, Dict, Optional

from mol import Molecule
from scf import SCFResult, SCFOptions


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_run_record(
    mol: Molecule,
    basis_name: str,
    opts: SCFOptions,
    res: SCFResult,
    label: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "timestamp_utc": utc_stamp(),
        "label": label,
        "inputs": {
            "basis": basis_name,
            "charge": mol.charge,
            "atoms_bohr": [
                {"Z": a.Z, "symbol": a.symbol, "R": a.R.tolist()} for a in mol.atoms
            ],
            "scf_options": asdict(opts),
        },
        "results": {
            "converged": bool(res.converged),
            "n_iter": int(res.n_iter),
            "E_elec": float(res.E_elec),
            "E_nuc": float(res.Enuc),
            "E_tot": float(res.E_tot),
            "eps": res.eps.tolist(),
        },
        "history": res.history,  # expects lists of floats
    }
    if extra:
        record["inputs"]["extra"] = extra
    return record


def save_run_record(path: str | Path, record: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(record, f, indent=2)
