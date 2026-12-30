"""
P5: Drug Fragment Scan — Acetaminophen N-H Bond
Uses formamide (HCONH2) as a minimal model for the amide/N-H bond in acetaminophen.
Formamide has 4 heavy atoms and captures the key N-H bond chemistry.

The N-H bond is stretched to model the oxidation step in CYP450 metabolism
(acetaminophen → NAPQI pathway).

Active space: (2e, 2o) — the N-H σ bonding and σ* antibonding orbitals.
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from quantum_lens.pipeline import run_energy_scan
from quantum_lens.plotting import (
    plot_energy_curves,
    plot_entanglement_overlay,
    plot_orbital_entropies,
)

OUTPUT_DIR = Path(__file__).parent / "results" / "drug_fragment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Formamide (HCONH2) geometry — N-H bond is the scanned coordinate.
# Geometry fully optimized at HF/STO-3G level using PySCF geometric optimizer.
#
# Optimized atom positions (Å):
#   C: -0.036725,  0.000, 0.094523
#   O: -0.139547,  0.000, 1.307855
#   N:  1.183689,  0.000, -0.597623
#   H(C): -0.894790, 0.000, -0.601827   (H bonded to C — fixed)
#   H(N,fixed): 1.213997, 0.000, -1.610408 (one N-H — fixed, d=1.013 Å)
#   H(N,scan): stretched along N-H2 direction (eq d=1.014 Å)
#
# Key validated bond lengths: C-O=1.218 Å, C-N=1.403 Å, C-N-H=121°/121°

# Direction unit vector from N toward the scanned H (from optimization)
N_POS = np.array([1.183689, 0.000000, -0.597623])
H_DIR = np.array([0.867212, 0.000000, 0.497940])  # normalized already


def make_formamide_geometry(d):
    """Generate formamide geometry with N-H bond at distance d."""
    h_scan = N_POS + d * H_DIR
    return (
        f"C -0.036725  0.000  0.094523; "
        f"O -0.139547  0.000  1.307855; "
        f"N  1.183689  0.000 -0.597623; "
        f"H -0.894790  0.000 -0.601827; "
        f"H  1.213997  0.000 -1.610408; "
        f"H  {h_scan[0]:.6f}  {h_scan[1]:.6f}  {h_scan[2]:.6f}"
    )


# We can't use the simple {d} template for formamide since the H position
# is computed from N position + direction * d. Use a custom loop instead.

from quantum_lens.pipeline import ScanResult
from quantum_lens.entanglement import compute_1rdm, orbital_entropy, total_entanglement

from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import ParityMapper
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer
from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock
from qiskit_nature.second_q.algorithms import GroundStateEigensolver
from qiskit_algorithms import VQE, NumPyMinimumEigensolver
from qiskit_algorithms.optimizers import COBYLA
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import Statevector

DISTANCES = np.linspace(0.9, 2.8, 15)
BASIS = "sto-3g"
ACTIVE_SPACE = (2, 2)

print("=" * 60)
print("Drug Fragment Scan: Formamide N-H Bond")
print(f"(model for acetaminophen → NAPQI metabolism)")
print(f"Distances: {len(DISTANCES)} points, {DISTANCES[0]:.2f} – {DISTANCES[-1]:.2f} Å")
print(f"Basis: {BASIS}, Active space: ({ACTIVE_SPACE[0]}e, {ACTIVE_SPACE[1]}o)")
print("=" * 60)

energies_hf = []
energies_vqe = []
energies_fci = []
ent_total = []
orb_ent_list = []

for idx, d in enumerate(DISTANCES):
    print(f"[{idx+1:2d}/{len(DISTANCES)}] d = {d:.4f} Å ... ", end="", flush=True)

    atom_str = make_formamide_geometry(d)
    driver = PySCFDriver(atom=atom_str, basis=BASIS)
    problem = driver.run()

    transformer = ActiveSpaceTransformer(
        num_electrons=ACTIVE_SPACE[0],
        num_spatial_orbitals=ACTIVE_SPACE[1],
    )
    problem = transformer.transform(problem)

    mapper = ParityMapper(num_particles=problem.num_particles)
    num_spatial = problem.num_spatial_orbitals

    # HF
    hf_energy = problem.reference_energy
    energies_hf.append(hf_energy)

    # FCI
    exact_gse = GroundStateEigensolver(mapper, NumPyMinimumEigensolver())
    exact_result = exact_gse.solve(problem)
    fci_energy = exact_result.total_energies[0]
    energies_fci.append(fci_energy)

    # VQE
    ansatz = UCCSD(
        num_spatial,
        problem.num_particles,
        mapper,
        initial_state=HartreeFock(num_spatial, problem.num_particles, mapper),
    )
    vqe = VQE(StatevectorEstimator(), ansatz, COBYLA(maxiter=200))
    vqe.initial_point = np.zeros(ansatz.num_parameters)

    vqe_gse = GroundStateEigensolver(mapper, vqe)
    vqe_result = vqe_gse.solve(problem)
    vqe_energy = vqe_result.total_energies[0]
    energies_vqe.append(vqe_energy)

    # Statevector -> entanglement
    optimal_params = vqe_result.raw_result.optimal_point
    bound_circuit = ansatz.assign_parameters(optimal_params)
    sv = Statevector(bound_circuit)

    rdm1 = compute_1rdm(sv.data, num_spatial, mapper)
    orb_ent = orbital_entropy(rdm1, num_spatial)
    t_ent = total_entanglement(orb_ent)

    orb_ent_list.append(orb_ent)
    ent_total.append(t_ent)

    err = abs(vqe_energy - fci_energy)
    print(
        f"HF={hf_energy:.6f}  VQE={vqe_energy:.6f}  "
        f"FCI={fci_energy:.6f}  err={err:.2e}  S={t_ent:.4f}"
    )

result = ScanResult(
    distances=np.array(DISTANCES),
    energies_hf=np.array(energies_hf),
    energies_vqe=np.array(energies_vqe),
    energies_fci=np.array(energies_fci),
    entanglement_total=np.array(ent_total),
    orbital_entropies=np.array(orb_ent_list),
    num_spatial_orbitals=num_spatial,
    molecule_name="Formamide (Drug Fragment)",
    bond_label="N–H",
)

result.save(OUTPUT_DIR / "drug_fragment_data.npz")

plot_energy_curves(result, save_path=OUTPUT_DIR / "drug_fragment_energy_curves.png")
plot_entanglement_overlay(result, save_path=OUTPUT_DIR / "drug_fragment_entanglement_overlay.png")
plot_orbital_entropies(
    result,
    orbital_labels=["N-H σ (bonding)", "N-H σ* (antibonding)"],
    save_path=OUTPUT_DIR / "drug_fragment_orbital_entropies.png",
)

# Summary
max_err = np.max(np.abs(result.energies_vqe - result.energies_fci))
eq_idx = np.argmin(result.energies_fci)
dis_idx = len(DISTANCES) - 1
print(f"\nMax VQE error: {max_err:.2e} Ha")
print(f"Entanglement: {result.entanglement_total[eq_idx]:.4f} (eq) -> "
      f"{result.entanglement_total[dis_idx]:.4f} (dissoc)")
ratio = result.entanglement_total[dis_idx] / max(result.entanglement_total[eq_idx], 1e-12)
print(f"Entanglement ratio (dissoc/eq): {ratio:.1f}x")

if result.entanglement_total[dis_idx] > result.entanglement_total[eq_idx]:
    print("✓ Entanglement increases at dissociation — physics correct!")
else:
    print("✗ WARNING: Entanglement did NOT increase — check active space!")

print(f"\nAll outputs in: {OUTPUT_DIR}")
