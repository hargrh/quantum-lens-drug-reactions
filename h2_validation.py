"""
P2: H2 Validation Pipeline
Complete VQE energy scan on H2 with entanglement analysis.
Scans H-H distance from 0.3 to 3.0 Angstroms, computing:
  - Hartree-Fock energy (classical baseline)
  - VQE energy (quantum result)
  - FCI energy (exact reference)
  - Single-orbital entropy from 1-RDM (entanglement metric)
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# --- Qiskit / Chemistry imports ---
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import ParityMapper
from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock
from qiskit_nature.second_q.algorithms import GroundStateEigensolver
from qiskit_algorithms import VQE, NumPyMinimumEigensolver
from qiskit_algorithms.optimizers import COBYLA
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import Statevector

from quantum_lens.entanglement import compute_1rdm, orbital_entropy, total_entanglement

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================
# Configuration
# ============================================================
DISTANCES = np.linspace(0.3, 3.0, 15)  # Angstroms
BASIS = "sto-3g"
MAX_VQE_ITER = 150
OUTPUT_DIR = Path(__file__).parent / "results" / "h2_validation"


# ============================================================
# Main pipeline
# ============================================================
def run_h2_scan():
    print("=" * 60)
    print("H2 Validation Pipeline — VQE Energy Scan + Entanglement")
    print("=" * 60)
    print(f"Distances: {len(DISTANCES)} points from {DISTANCES[0]:.2f} to {DISTANCES[-1]:.2f} Å")
    print(f"Basis: {BASIS}")
    print()

    # Storage
    energies_hf = []
    energies_vqe = []
    energies_fci = []
    entanglement_total = []
    orbital_entropies_list = []

    for idx, d in enumerate(DISTANCES):
        print(f"[{idx+1:2d}/{len(DISTANCES)}] d = {d:.4f} Å ... ", end="", flush=True)

        # Build molecule
        atom_str = f"H 0 0 0; H 0 0 {d}"
        driver = PySCFDriver(atom=atom_str, basis=BASIS)
        problem = driver.run()

        mapper = ParityMapper(num_particles=problem.num_particles)
        num_spatial = problem.num_spatial_orbitals
        num_particles = problem.num_particles

        # --- HF energy (from PySCF driver) ---
        hf_energy = problem.reference_energy
        energies_hf.append(hf_energy)

        # --- FCI energy (exact diagonalization) ---
        numpy_solver = NumPyMinimumEigensolver()
        exact_gse = GroundStateEigensolver(mapper, numpy_solver)
        exact_result = exact_gse.solve(problem)
        fci_energy = exact_result.total_energies[0]
        energies_fci.append(fci_energy)

        # --- VQE energy ---
        ansatz = UCCSD(
            num_spatial,
            num_particles,
            mapper,
            initial_state=HartreeFock(num_spatial, num_particles, mapper),
        )
        estimator = StatevectorEstimator()
        optimizer = COBYLA(maxiter=MAX_VQE_ITER)
        vqe = VQE(estimator, ansatz, optimizer)
        vqe.initial_point = np.zeros(ansatz.num_parameters)

        vqe_gse = GroundStateEigensolver(mapper, vqe)
        vqe_result = vqe_gse.solve(problem)
        vqe_energy = vqe_result.total_energies[0]
        energies_vqe.append(vqe_energy)

        # --- Extract statevector for entanglement analysis ---
        # Rebuild circuit with optimal parameters and get statevector
        optimal_params = vqe_result.raw_result.optimal_point
        bound_circuit = ansatz.assign_parameters(optimal_params)
        sv = Statevector(bound_circuit)

        # --- Entanglement metrics ---
        rdm1 = compute_1rdm(sv.data, num_spatial, mapper)
        orb_ent = orbital_entropy(rdm1, num_spatial)
        total_ent = total_entanglement(orb_ent)

        orbital_entropies_list.append(orb_ent)
        entanglement_total.append(total_ent)

        vqe_error = abs(vqe_energy - fci_energy)
        print(
            f"HF={hf_energy:.6f}  VQE={vqe_energy:.6f}  "
            f"FCI={fci_energy:.6f}  err={vqe_error:.2e}  "
            f"S_total={total_ent:.4f}"
        )

    # Convert to arrays
    energies_hf = np.array(energies_hf)
    energies_vqe = np.array(energies_vqe)
    energies_fci = np.array(energies_fci)
    entanglement_total = np.array(entanglement_total)
    orbital_entropies_arr = np.array(orbital_entropies_list)

    # ============================================================
    # Save raw data
    # ============================================================
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.savez(
        OUTPUT_DIR / "h2_scan_data.npz",
        distances=DISTANCES,
        energies_hf=energies_hf,
        energies_vqe=energies_vqe,
        energies_fci=energies_fci,
        entanglement_total=entanglement_total,
        orbital_entropies=orbital_entropies_arr,
    )
    print(f"\nRaw data saved to {OUTPUT_DIR / 'h2_scan_data.npz'}")

    # ============================================================
    # Plot 1: Energy curves (HF vs VQE vs FCI)
    # ============================================================
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(DISTANCES, energies_hf, "b--", linewidth=1.5, label="Hartree-Fock")
    ax.plot(DISTANCES, energies_vqe, "ro", markersize=6, label="VQE (UCCSD)")
    ax.plot(DISTANCES, energies_fci, "k-", linewidth=1.5, label="Exact (FCI)")
    ax.set_xlabel("H–H Distance (Å)", fontsize=14)
    ax.set_ylabel("Energy (Hartree)", fontsize=14)
    ax.set_title("H₂ Ground State Energy — VQE vs Classical Methods", fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=12)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "h2_energy_curves.png", dpi=150)
    print(f"Energy plot saved to {OUTPUT_DIR / 'h2_energy_curves.png'}")

    # ============================================================
    # Plot 2: Energy + Entanglement overlay (dual y-axis)
    # ============================================================
    fig2, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    # Energy on left axis
    ax1.plot(DISTANCES, energies_fci, "k-", linewidth=1.5, label="FCI Energy")
    ax1.plot(DISTANCES, energies_vqe, "ro", markersize=5, label="VQE Energy")
    ax1.set_xlabel("H–H Distance (Å)", fontsize=14)
    ax1.set_ylabel("Energy (Hartree)", fontsize=14, color="black")
    ax1.tick_params(axis="y", labelcolor="black", labelsize=12)
    ax1.tick_params(axis="x", labelsize=12)

    # Entanglement on right axis
    ax2.plot(DISTANCES, entanglement_total, "g-s", linewidth=2, markersize=5, label="Total Entanglement")
    ax2.set_ylabel("Total Orbital Entanglement", fontsize=14, color="green")
    ax2.tick_params(axis="y", labelcolor="green", labelsize=12)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=12, loc="center right")

    ax1.set_title("H₂ Energy and Orbital Entanglement Along Dissociation", fontsize=16)
    ax1.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(OUTPUT_DIR / "h2_energy_entanglement_overlay.png", dpi=150)
    print(f"Overlay plot saved to {OUTPUT_DIR / 'h2_energy_entanglement_overlay.png'}")

    # ============================================================
    # Plot 3: Per-orbital entanglement
    # ============================================================
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    for orb_idx in range(orbital_entropies_arr.shape[1]):
        ax3.plot(
            DISTANCES, orbital_entropies_arr[:, orb_idx],
            "-o", markersize=4, label=f"Orbital {orb_idx} (σ{'g' if orb_idx == 0 else 'u*'})"
        )
    ax3.set_xlabel("H–H Distance (Å)", fontsize=14)
    ax3.set_ylabel("Single-Orbital Entropy", fontsize=14)
    ax3.set_title("H₂ Per-Orbital Entanglement Along Dissociation", fontsize=16)
    ax3.legend(fontsize=12)
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(labelsize=12)
    fig3.tight_layout()
    fig3.savefig(OUTPUT_DIR / "h2_orbital_entropies.png", dpi=150)
    print(f"Orbital entropy plot saved to {OUTPUT_DIR / 'h2_orbital_entropies.png'}")

    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    max_vqe_error = np.max(np.abs(energies_vqe - energies_fci))
    mean_vqe_error = np.mean(np.abs(energies_vqe - energies_fci))
    eq_idx = np.argmin(energies_fci)
    dissoc_idx = len(DISTANCES) - 1

    print(f"Max VQE error:  {max_vqe_error:.2e} Ha")
    print(f"Mean VQE error: {mean_vqe_error:.2e} Ha")
    print(f"Equilibrium (d={DISTANCES[eq_idx]:.2f} Å): entanglement = {entanglement_total[eq_idx]:.4f}")
    print(f"Dissociation (d={DISTANCES[dissoc_idx]:.2f} Å): entanglement = {entanglement_total[dissoc_idx]:.4f}")
    print(f"Entanglement ratio (dissoc/eq): {entanglement_total[dissoc_idx] / max(entanglement_total[eq_idx], 1e-12):.1f}x")

    # Verify expected physics
    if entanglement_total[dissoc_idx] > entanglement_total[eq_idx]:
        print("✓ Entanglement increases at dissociation — physics correct!")
    else:
        print("✗ WARNING: Entanglement did NOT increase at dissociation — check pipeline!")

    if max_vqe_error < 1e-3:
        print("✓ VQE matches FCI to within 1 mHa — algorithm working!")
    else:
        print(f"⚠ VQE error exceeds 1 mHa at some distances — may need more iterations")

    print(f"\nAll outputs in: {OUTPUT_DIR}")
    print("PIPELINE COMPLETE")


if __name__ == "__main__":
    run_h2_scan()
