from datetime import datetime
from mol import Molecule
from basis import build_basis, assert_s_only
from scf import rhf_scf, SCFOptions
from runlog import make_run_record, save_run_record

R = 0.74  # Angstrom
mol = Molecule.from_angstrom(
    atoms=[("H", 1, [0,0,0]), ("H", 1, [0,0,R])],
    charge=0
)
basis_name = "STO-3G"
basis = build_basis(mol, basis_name)
assert_s_only(basis)

opts = SCFOptions(verbose=True)
res = rhf_scf(mol, basis, opts)
print(f"RHF:  E_elec={res.E_elec:+.12f}  E_tot={res.E_tot:+.12f}")

#record = make_run_record(
#    mol=mol,
#    basis_name=basis_name,
#    opts=opts,
#    res=res,
#    label=f"Hminus R={R:.2f} Å",
#    extra={"R_angstrom": R},
#)

#stamp = datetime.now().strftime("%m.%d_%H_%M")
#save_run_record(f"runs/{stamp}_Hminus_{basis_name}.json", record)
