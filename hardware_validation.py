"""
H4: Hardware Validation — Submit VQE jobs to IBM Quantum

Runs VQE on 5 key geometries from the drug fragment scan on real IBM hardware.
Compares hardware energies against simulator results.

PREREQUISITES:
  1. Set your IBM Quantum API token:
     from qiskit_ibm_runtime import QiskitRuntimeService
     QiskitRuntimeService.save_account(channel="ibm_quantum", token="YOUR_TOKEN")

  2. Run drug_fragment_scan.py first to generate simulator baseline data.

Usage:
  python hardware_validation.py              # Run on real hardware
  python hardware_validation.py --dry-run    # Test with local simulator (no hardware needed)
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import ParityMapper
from qiskit_nature.second_q.transformers import ActiveSpaceTransformer
from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock
from qiskit_nature.second_q.algorithms import GroundStateEigensolver
from qiskit_algorithms import VQE
from qiskit_algorithms.optimizers import COBYLA

OUTPUT_DIR = Path(__file__).parent / "results" / "hardware_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load simulator baseline
BASELINE_PATH = Path(__file__).parent / "results" / "drug_fragment" / "drug_fragment_data.npz"
baseline = np.load(BASELINE_PATH)

# Select 5 key geometries: near-equilibrium, 2 mid-points, transition region, stretched
all_distances = baseline["distances"]
all_energies_sim = baseline["energies_vqe"]
all_entanglement_sim = baseline["entanglement_total"]

eq_idx = np.argmin(baseline["energies_fci"])
key_indices = [
    eq_idx,                          # equilibrium
    eq_idx + 2,                      # early stretch
    len(all_distances) // 2,         # mid-point
    len(all_distances) * 3 // 4,     # transition region
    len(all_distances) - 1,          # fully stretched
]
key_indices = sorted(set(np.clip(key_indices, 0, len(all_distances) - 1)))

KEY_DISTANCES = all_distances[key_indices]
SIM_ENERGIES = all_energies_sim[key_indices]
SIM_ENTANGLEMENT = all_entanglement_sim[key_indices]

# Formamide geometry builder (same as drug_fragment_scan.py)
N_POS = np.array([1.183689, 0.000000, -0.597623])
H_DIR = np.array([0.867212, 0.000000, 0.497940])  # normalized

def make_formamide_geometry(d):
    h_scan = N_POS + d * H_DIR
    return (
        f"C -0.036725  0.000  0.094523; "
        f"O -0.139547  0.000  1.307855; "
        f"N  1.183689  0.000 -0.597623; "
        f"H -0.894790  0.000 -0.601827; "
        f"H  1.213997  0.000 -1.610408; "
        f"H  {h_scan[0]:.6f}  {h_scan[1]:.6f}  {h_scan[2]:.6f}"
    )

BASIS = "sto-3g"
ACTIVE_SPACE = (2, 2)

DRY_RUN = "--dry-run" in sys.argv


def get_estimator():
    """Get the appropriate Estimator: hardware or simulator."""
    if DRY_RUN:
        print("DRY RUN MODE — using local StatevectorEstimator")
        from qiskit.primitives import StatevectorEstimator
        return StatevectorEstimator(), "simulator"
    else:
        print("HARDWARE MODE — connecting to IBM Quantum")
        from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2

        service = QiskitRuntimeService(channel="ibm_quantum")
        # Get least busy backend with >= 2 qubits
        backend = service.least_busy(min_num_qubits=2, simulator=False)
        print(f"Selected backend: {backend.name}")

        estimator = EstimatorV2(backend=backend)
        estimator.options.resilience_level = 1  # T-REx readout mitigation
        estimator.options.default_shots = 8192
        return estimator, backend.name


print("=" * 60)
print("Hardware Validation — Drug Fragment (Formamide N-H)")
print(f"Key distances: {KEY_DISTANCES}")
print(f"Mode: {'DRY RUN (simulator)' if DRY_RUN else 'REAL HARDWARE'}")
print("=" * 60)

estimator, backend_name = get_estimator()

hw_energies = []

for idx, d in enumerate(KEY_DISTANCES):
    print(f"\n[{idx+1}/{len(KEY_DISTANCES)}] d = {d:.4f} Å")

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

    ansatz = UCCSD(
        num_spatial,
        problem.num_particles,
        mapper,
        initial_state=HartreeFock(num_spatial, problem.num_particles, mapper),
    )

    vqe = VQE(estimator, ansatz, COBYLA(maxiter=200))
    vqe.initial_point = np.zeros(ansatz.num_parameters)

    vqe_gse = GroundStateEigensolver(mapper, vqe)
    vqe_result = vqe_gse.solve(problem)
    hw_energy = vqe_result.total_energies[0]
    hw_energies.append(hw_energy)

    sim_e = SIM_ENERGIES[idx]
    print(f"  Simulator: {sim_e:.6f} Ha")
    print(f"  Hardware:  {hw_energy:.6f} Ha")
    print(f"  Diff:      {abs(hw_energy - sim_e):.6f} Ha ({abs(hw_energy - sim_e)*627.5:.2f} kcal/mol)")

hw_energies = np.array(hw_energies)

# Save results
np.savez(
    OUTPUT_DIR / "hardware_results.npz",
    distances=KEY_DISTANCES,
    hw_energies=hw_energies,
    sim_energies=SIM_ENERGIES,
    sim_entanglement=SIM_ENTANGLEMENT,
    backend_name=backend_name,
)

# ============================================================
# Plot: Hardware points overlaid on simulator curves
# ============================================================
fig, ax1 = plt.subplots(figsize=(10, 6))
ax2 = ax1.twinx()

# Full simulator curves (from baseline)
ax1.plot(all_distances, baseline["energies_fci"], "k-", linewidth=1.5, label="FCI (simulator)")
ax1.plot(all_distances, all_energies_sim, "r-", linewidth=1, alpha=0.5, label="VQE (simulator)")

# Hardware points with error bars
hw_errors = np.abs(hw_energies - SIM_ENERGIES)
ax1.errorbar(KEY_DISTANCES, hw_energies, yerr=hw_errors,
             fmt="D", color="red", markersize=10, capsize=5,
             linewidth=2, label=f"VQE ({backend_name})", zorder=5)

# Entanglement curve
ax2.plot(all_distances, all_entanglement_sim, "g-s",
         linewidth=2, markersize=4, label="Entanglement (simulator)")

ax1.set_xlabel("N–H Distance (Å)", fontsize=14)
ax1.set_ylabel("Energy (Hartree)", fontsize=14)
ax2.set_ylabel("Total Orbital Entanglement", fontsize=14, color="green")
ax2.tick_params(axis="y", labelcolor="green")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=11, loc="center right")

ax1.set_title("Drug Fragment — Hardware Validation", fontsize=16)
ax1.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "hardware_overlay.png", dpi=150)
print(f"\nPlot saved: {OUTPUT_DIR / 'hardware_overlay.png'}")

# Summary
print("\n" + "=" * 60)
print("HARDWARE VALIDATION SUMMARY")
print("=" * 60)
print(f"Backend: {backend_name}")
print(f"{'Distance':>10} {'Sim (Ha)':>12} {'HW (Ha)':>12} {'Diff (mHa)':>12}")
print("-" * 50)
for i in range(len(KEY_DISTANCES)):
    diff = (hw_energies[i] - SIM_ENERGIES[i]) * 1000
    print(f"{KEY_DISTANCES[i]:>10.4f} {SIM_ENERGIES[i]:>12.6f} {hw_energies[i]:>12.6f} {diff:>12.2f}")
mae = np.mean(np.abs(hw_energies - SIM_ENERGIES))
print(f"\nMean absolute error: {mae:.6f} Ha ({mae*627.5:.2f} kcal/mol)")
print(f"All outputs in: {OUTPUT_DIR}")
