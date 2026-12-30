"""
R1: Noisy Simulator Analysis
Run the drug fragment scan on Qiskit Aer with a synthetic noise model.
Compares: ideal simulator vs noisy simulator.
Shows noise impact on energy accuracy and entanglement metrics.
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
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit.compiler import transpile

from quantum_lens.entanglement import compute_1rdm, orbital_entropy, total_entanglement

OUTPUT_DIR = Path(__file__).parent / "results" / "noisy_sim"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Formamide geometry (same as drug_fragment_scan.py)
N_POS = np.array([1.183689, 0.000000, -0.597623])
H_DIR = np.array([0.867212, 0.000000, 0.497940])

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

# Build a realistic noise model for a 2-qubit system
def make_noise_model(error_rate=0.01):
    """Create a simple depolarizing noise model."""
    noise_model = NoiseModel()
    # Single-qubit gate error
    error_1q = depolarizing_error(error_rate, 1)
    # Two-qubit gate error (typically ~10x worse)
    error_2q = depolarizing_error(error_rate * 10, 2)
    noise_model.add_all_qubit_quantum_error(error_1q, ['u1', 'u2', 'u3', 'rx', 'ry', 'rz'])
    noise_model.add_all_qubit_quantum_error(error_2q, ['cx', 'ecr'])
    return noise_model

# Use 5 key distances (same as hardware validation)
baseline = np.load(Path(__file__).parent / "results" / "drug_fragment" / "drug_fragment_data.npz")
all_distances = baseline["distances"]
eq_idx = np.argmin(baseline["energies_fci"])
key_indices = sorted(set(np.clip([
    eq_idx, eq_idx + 2, len(all_distances) // 2,
    len(all_distances) * 3 // 4, len(all_distances) - 1
], 0, len(all_distances) - 1)))

DISTANCES = all_distances[key_indices]
IDEAL_ENERGIES = baseline["energies_vqe"][key_indices]
IDEAL_FCI = baseline["energies_fci"][key_indices]
IDEAL_ENT = baseline["entanglement_total"][key_indices]

BASIS = "sto-3g"
ACTIVE_SPACE = (2, 2)

# Run noisy VQE at multiple noise levels
NOISE_LEVELS = [0.001, 0.005, 0.01]

print("=" * 60)
print("R1: Noisy Simulator Analysis — Drug Fragment")
print(f"Distances: {len(DISTANCES)} key points")
print(f"Noise levels: {NOISE_LEVELS}")
print("=" * 60)

results = {}
for noise_rate in NOISE_LEVELS:
    print(f"\n--- Noise rate: {noise_rate} ---")
    noise_model = make_noise_model(noise_rate)
    noisy_sim = AerSimulator(noise_model=noise_model)
    noisy_estimator = AerEstimator.from_backend(noisy_sim)

    noisy_energies = []
    for idx, d in enumerate(DISTANCES):
        print(f"  [{idx+1}/{len(DISTANCES)}] d = {d:.4f} Å ... ", end="", flush=True)

        atom_str = make_formamide_geometry(d)
        driver = PySCFDriver(atom=atom_str, basis=BASIS)
        problem = driver.run()
        transformer = ActiveSpaceTransformer(num_electrons=ACTIVE_SPACE[0], num_spatial_orbitals=ACTIVE_SPACE[1])
        problem = transformer.transform(problem)
        mapper = ParityMapper(num_particles=problem.num_particles)
        num_spatial = problem.num_spatial_orbitals

        ansatz_raw = UCCSD(
            num_spatial, problem.num_particles, mapper,
            initial_state=HartreeFock(num_spatial, problem.num_particles, mapper),
        )
        # Decompose UCCSD to basic gates so Aer can simulate it
        ansatz = transpile(ansatz_raw, basis_gates=["cx", "u3"], optimization_level=0)
        vqe = VQE(noisy_estimator, ansatz, COBYLA(maxiter=200))
        vqe.initial_point = np.zeros(ansatz.num_parameters)

        vqe_gse = GroundStateEigensolver(mapper, vqe)
        vqe_result = vqe_gse.solve(problem)
        e = vqe_result.total_energies[0]
        noisy_energies.append(e)
        diff = (e - IDEAL_ENERGIES[idx]) * 1000
        print(f"E={e:.6f}  diff={diff:+.2f} mHa")

    results[noise_rate] = np.array(noisy_energies)

# Save
np.savez(
    OUTPUT_DIR / "noisy_sim_data.npz",
    distances=DISTANCES,
    ideal_energies=IDEAL_ENERGIES,
    ideal_fci=IDEAL_FCI,
    ideal_entanglement=IDEAL_ENT,
    noise_levels=np.array(NOISE_LEVELS),
    **{f"noisy_{r}": results[r] for r in NOISE_LEVELS},
)

# Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Left: Energy comparison
ax1.plot(DISTANCES, IDEAL_FCI, "k-", linewidth=2, label="FCI (exact)")
ax1.plot(DISTANCES, IDEAL_ENERGIES, "go", markersize=8, label="VQE (ideal)")
colors = ["#1f77b4", "#ff7f0e", "#d62728"]
for i, (rate, energies) in enumerate(results.items()):
    ax1.plot(DISTANCES, energies, "s--", color=colors[i], markersize=7,
             label=f"VQE (noise={rate})")
ax1.set_xlabel("N–H Distance (Å)", fontsize=13)
ax1.set_ylabel("Energy (Hartree)", fontsize=13)
ax1.set_title("Energy: Ideal vs Noisy Simulator", fontsize=15)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# Right: Error vs noise level
errors_by_noise = []
for rate in NOISE_LEVELS:
    mae = np.mean(np.abs(results[rate] - IDEAL_FCI)) * 1000
    errors_by_noise.append(mae)
ax2.bar([f"{r*100:.1f}%" for r in NOISE_LEVELS], errors_by_noise, color=colors)
ax2.set_xlabel("Gate Error Rate", fontsize=13)
ax2.set_ylabel("Mean Absolute Error (mHa)", fontsize=13)
ax2.set_title("Noise Impact on VQE Accuracy", fontsize=15)
ax2.grid(True, alpha=0.3, axis="y")
for i, v in enumerate(errors_by_noise):
    ax2.text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=11)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "noisy_sim_comparison.png", dpi=150)
print(f"\nPlot saved: {OUTPUT_DIR / 'noisy_sim_comparison.png'}")

# Summary
print("\n" + "=" * 60)
print("NOISY SIMULATOR SUMMARY")
print("=" * 60)
print(f"{'Noise Rate':>12} {'MAE (mHa)':>12} {'Max Error (mHa)':>16}")
print("-" * 45)
for rate in NOISE_LEVELS:
    mae = np.mean(np.abs(results[rate] - IDEAL_FCI)) * 1000
    max_e = np.max(np.abs(results[rate] - IDEAL_FCI)) * 1000
    print(f"{rate:>12.3f} {mae:>12.2f} {max_e:>16.2f}")
print(f"\nIdeal VQE MAE: {np.mean(np.abs(IDEAL_ENERGIES - IDEAL_FCI))*1000:.2f} mHa")
