"""
R4: Multiple Drug/Bond Comparison
Compare entanglement profiles across different bond types:
  1. Formamide N-H (amide bond — acetaminophen model, already computed)
  2. Methanol O-H (alcohol bond — aspirin metabolite model)
  3. Methylamine C-N (amine bond — caffeine/drug amine model)

Shows that different bond types produce different entanglement signatures.
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quantum_lens.pipeline import run_energy_scan, ScanResult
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

OUTPUT_DIR = Path(__file__).parent / "results" / "multi_drug"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DISTANCES = np.linspace(0.8, 2.8, 12)
BASIS = "sto-3g"
ACTIVE_SPACE = (2, 2)

# ============================================================
# Molecule definitions
# ============================================================

# Methanol CH3OH — O-H bond stretch
# Optimized geometry (approximate HF/STO-3G)
def make_methanol_geometry(d):
    """Methanol with O-H bond at distance d along +z from O."""
    return (
        f"C  0.000  0.000  0.000; "
        f"O  1.430  0.000  0.000; "
        f"H -0.520  0.890  0.000; "
        f"H -0.520 -0.890  0.000; "
        f"H -0.520  0.000  0.890; "
        f"H  {1.430 + d * 0.587785:.6f}  0.000  {d * 0.809017:.6f}"
    )  # H stretched at ~54° from C-O axis (tetrahedral angle on O)

# Methylamine CH3NH2 — C-N bond stretch
def make_methylamine_geometry(d):
    """Methylamine with C-N bond at distance d."""
    return (
        f"C  0.000  0.000  0.000; "
        f"N  {d}    0.000  0.000; "
        f"H -0.520  0.890  0.000; "
        f"H -0.520 -0.890  0.000; "
        f"H -0.520  0.000  0.890; "
        f"H  {d + 0.400}  0.820  0.000; "
        f"H  {d + 0.400} -0.820  0.000"
    )


def run_custom_scan(name, geom_func, distances, bond_label):
    """Run a VQE scan with a custom geometry function."""
    print(f"\n{'=' * 60}")
    print(f"Scanning: {name} ({bond_label} stretch)")
    print(f"{'=' * 60}")

    energies_hf, energies_vqe, energies_fci = [], [], []
    ent_total, orb_ent_list = [], []

    for idx, d in enumerate(distances):
        print(f"  [{idx+1}/{len(distances)}] d = {d:.4f} Å ... ", end="", flush=True)
        atom_str = geom_func(d)

        driver = PySCFDriver(atom=atom_str, basis=BASIS)
        problem = driver.run()
        transformer = ActiveSpaceTransformer(num_electrons=ACTIVE_SPACE[0], num_spatial_orbitals=ACTIVE_SPACE[1])
        problem = transformer.transform(problem)
        mapper = ParityMapper(num_particles=problem.num_particles)
        num_spatial = problem.num_spatial_orbitals

        energies_hf.append(problem.reference_energy)

        exact_gse = GroundStateEigensolver(mapper, NumPyMinimumEigensolver())
        energies_fci.append(exact_gse.solve(problem).total_energies[0])

        ansatz = UCCSD(
            num_spatial, problem.num_particles, mapper,
            initial_state=HartreeFock(num_spatial, problem.num_particles, mapper),
        )
        vqe = VQE(StatevectorEstimator(), ansatz, COBYLA(maxiter=200))
        vqe.initial_point = np.zeros(ansatz.num_parameters)
        vqe_gse = GroundStateEigensolver(mapper, vqe)
        vqe_result = vqe_gse.solve(problem)
        energies_vqe.append(vqe_result.total_energies[0])

        optimal_params = vqe_result.raw_result.optimal_point
        sv = Statevector(ansatz.assign_parameters(optimal_params))
        rdm1 = compute_1rdm(sv.data, num_spatial, mapper)
        orb_ent = orbital_entropy(rdm1, num_spatial)
        t_ent = total_entanglement(orb_ent)
        orb_ent_list.append(orb_ent)
        ent_total.append(t_ent)

        err = abs(energies_vqe[-1] - energies_fci[-1])
        print(f"err={err:.2e}  S={t_ent:.4f}")

    return ScanResult(
        distances=np.array(distances),
        energies_hf=np.array(energies_hf),
        energies_vqe=np.array(energies_vqe),
        energies_fci=np.array(energies_fci),
        entanglement_total=np.array(ent_total),
        orbital_entropies=np.array(orb_ent_list),
        num_spatial_orbitals=num_spatial,
        molecule_name=name,
        bond_label=bond_label,
    )


# Run scans
methanol_result = run_custom_scan("Methanol", make_methanol_geometry, DISTANCES, "O–H")
methanol_result.save(OUTPUT_DIR / "methanol_data.npz")

methylamine_result = run_custom_scan("Methylamine", make_methylamine_geometry, DISTANCES, "C–N")
methylamine_result.save(OUTPUT_DIR / "methylamine_data.npz")

# Load formamide baseline
formamide = np.load(Path(__file__).parent / "results" / "drug_fragment" / "drug_fragment_data.npz")

# ============================================================
# Comparison plot
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

all_results = [
    ("Formamide (N–H)", formamide["distances"], formamide["entanglement_total"],
     formamide["energies_hf"], formamide["energies_fci"]),
    ("Methanol (O–H)", methanol_result.distances, methanol_result.entanglement_total,
     methanol_result.energies_hf, methanol_result.energies_fci),
    ("Methylamine (C–N)", methylamine_result.distances, methylamine_result.entanglement_total,
     methylamine_result.energies_hf, methylamine_result.energies_fci),
]

# 1: Normalized entanglement comparison
ax = axes[0]
for name, dists, ent, _, _ in all_results:
    d_norm = (dists - dists.min()) / (dists.max() - dists.min())
    s_max = ent.max()
    s_norm = ent / s_max if s_max > 0 else ent
    ax.plot(d_norm, s_norm, "-o", markersize=4, linewidth=2, label=name)
ax.set_xlabel("Normalized Reaction Coordinate", fontsize=12)
ax.set_ylabel("Normalized Entanglement", fontsize=12)
ax.set_title("Entanglement Profiles by Bond Type", fontsize=14)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# 2: Correlation energy (HF failure) comparison
ax = axes[1]
for name, dists, ent, e_hf, e_fci in all_results:
    corr_e = np.abs(e_hf - e_fci) * 1000
    ax.plot(dists, corr_e, "-s", markersize=4, linewidth=2, label=name)
ax.set_xlabel("Bond Distance (Å)", fontsize=12)
ax.set_ylabel("Correlation Energy (mHa)", fontsize=12)
ax.set_title("HF Failure by Bond Type", fontsize=14)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# 3: Peak entanglement rate
ax = axes[2]
from correlation_analysis import finite_diff
peak_rates = []
for name, dists, ent, _, _ in all_results:
    dS = finite_diff(ent, dists)
    peak_rates.append(np.max(dS))
ax.bar([n.split("(")[0].strip() for n, _, _, _, _ in all_results], peak_rates,
       color=["#2196F3", "#FF9800", "#4CAF50"])
ax.set_ylabel("Max dS/dd (per Å)", fontsize=12)
ax.set_title("Peak Entanglement Rate by Bond Type", fontsize=14)
for i, v in enumerate(peak_rates):
    ax.text(i, v + 0.2, f"{v:.1f}", ha="center", fontsize=11)
ax.grid(True, alpha=0.3, axis="y")

fig.suptitle("Multi-Drug Comparison: Entanglement Across Bond Types", fontsize=16, y=1.02)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "multi_drug_comparison.png", dpi=150, bbox_inches="tight")
print(f"\nComparison plot saved: {OUTPUT_DIR / 'multi_drug_comparison.png'}")

# Summary
print("\n" + "=" * 60)
print("MULTI-DRUG COMPARISON SUMMARY")
print("=" * 60)
for name, dists, ent, e_hf, e_fci in all_results:
    eq_idx = np.argmin(e_fci) if len(e_fci) > 0 else 0
    ratio = ent[-1] / max(ent[eq_idx], 1e-12)
    dS = finite_diff(ent, dists)
    print(f"{name:25s}: S_eq={ent[eq_idx]:.3f}  S_dissoc={ent[-1]:.3f}  "
          f"ratio={ratio:.1f}x  peak_dS={np.max(dS):.1f}")
print(f"\nAll outputs in: {OUTPUT_DIR}")
