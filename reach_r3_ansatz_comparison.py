"""
R3: Ansatz Comparison — UCCSD vs RealAmplitudes
Compare convergence, circuit depth, and entanglement metrics
between the chemically-motivated UCCSD and hardware-efficient RealAmplitudes.
Uses H2 for fast comparison (15 distances).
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
from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock
from qiskit_nature.second_q.algorithms import GroundStateEigensolver
from qiskit_algorithms import VQE, NumPyMinimumEigensolver
from qiskit_algorithms.optimizers import COBYLA
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import Statevector
from qiskit.circuit.library import RealAmplitudes

from quantum_lens.entanglement import compute_1rdm, orbital_entropy, total_entanglement

OUTPUT_DIR = Path(__file__).parent / "results" / "ansatz_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DISTANCES = np.linspace(0.3, 3.0, 15)
BASIS = "sto-3g"

print("=" * 60)
print("R3: Ansatz Comparison — UCCSD vs RealAmplitudes on H₂")
print("=" * 60)

results = {}

for ansatz_name in ["UCCSD", "RealAmplitudes"]:
    print(f"\n--- {ansatz_name} ---")
    energies_vqe = []
    energies_fci = []
    ent_total = []
    circuit_depths = []

    for idx, d in enumerate(DISTANCES):
        print(f"  [{idx+1}/{len(DISTANCES)}] d = {d:.4f} Å ... ", end="", flush=True)

        atom_str = f"H 0 0 0; H 0 0 {d}"
        driver = PySCFDriver(atom=atom_str, basis=BASIS)
        problem = driver.run()
        mapper = ParityMapper(num_particles=problem.num_particles)
        num_spatial = problem.num_spatial_orbitals

        # FCI
        exact_gse = GroundStateEigensolver(mapper, NumPyMinimumEigensolver())
        exact_result = exact_gse.solve(problem)
        fci_energy = exact_result.total_energies[0]
        energies_fci.append(fci_energy)

        # Build ansatz
        if ansatz_name == "UCCSD":
            ansatz = UCCSD(
                num_spatial, problem.num_particles, mapper,
                initial_state=HartreeFock(num_spatial, problem.num_particles, mapper),
            )
        else:
            # RealAmplitudes with HF initial state prepended
            hf = HartreeFock(num_spatial, problem.num_particles, mapper)
            ra = RealAmplitudes(num_qubits=hf.num_qubits, reps=3, entanglement="full")
            ansatz = hf.compose(ra)

        circuit_depths.append(ansatz.decompose().depth())

        # VQE
        vqe = VQE(StatevectorEstimator(), ansatz, COBYLA(maxiter=200))
        vqe.initial_point = np.zeros(ansatz.num_parameters)

        vqe_gse = GroundStateEigensolver(mapper, vqe)
        vqe_result = vqe_gse.solve(problem)
        vqe_energy = vqe_result.total_energies[0]
        energies_vqe.append(vqe_energy)

        # Entanglement
        optimal_params = vqe_result.raw_result.optimal_point
        bound_circuit = ansatz.assign_parameters(optimal_params)
        sv = Statevector(bound_circuit)
        rdm1 = compute_1rdm(sv.data, num_spatial, mapper)
        orb_ent = orbital_entropy(rdm1, num_spatial)
        t_ent = total_entanglement(orb_ent)
        ent_total.append(t_ent)

        err = abs(vqe_energy - fci_energy)
        print(f"err={err:.2e}  S={t_ent:.4f}  depth={circuit_depths[-1]}")

    results[ansatz_name] = {
        "energies_vqe": np.array(energies_vqe),
        "energies_fci": np.array(energies_fci),
        "entanglement": np.array(ent_total),
        "depths": np.array(circuit_depths),
    }

# Save
np.savez(
    OUTPUT_DIR / "ansatz_comparison_data.npz",
    distances=DISTANCES,
    **{f"{name}_{key}": val for name, data in results.items() for key, val in data.items()},
)

# Plot
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1: Energy error comparison
ax = axes[0]
for name, data in results.items():
    errors = np.abs(data["energies_vqe"] - data["energies_fci"]) * 1000
    ax.plot(DISTANCES, errors, "-o", markersize=5, label=name)
ax.set_xlabel("H–H Distance (Å)", fontsize=12)
ax.set_ylabel("VQE Error (mHa)", fontsize=12)
ax.set_title("Energy Accuracy", fontsize=14)
ax.set_yscale("log")
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# 2: Entanglement comparison
ax = axes[1]
for name, data in results.items():
    ax.plot(DISTANCES, data["entanglement"], "-o", markersize=5, label=name)
ax.set_xlabel("H–H Distance (Å)", fontsize=12)
ax.set_ylabel("Total Entanglement", fontsize=12)
ax.set_title("Entanglement Profile", fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# 3: Circuit depth comparison
ax = axes[2]
names = list(results.keys())
mean_depths = [np.mean(results[n]["depths"]) for n in names]
ax.bar(names, mean_depths, color=["#2196F3", "#FF9800"])
ax.set_ylabel("Circuit Depth (decomposed)", fontsize=12)
ax.set_title("Circuit Complexity", fontsize=14)
for i, v in enumerate(mean_depths):
    ax.text(i, v + 0.5, f"{v:.0f}", ha="center", fontsize=12)
ax.grid(True, alpha=0.3, axis="y")

fig.suptitle("H₂: UCCSD vs RealAmplitudes Ansatz Comparison", fontsize=16, y=1.02)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "ansatz_comparison.png", dpi=150, bbox_inches="tight")
print(f"\nPlot saved: {OUTPUT_DIR / 'ansatz_comparison.png'}")

# Summary
print("\n" + "=" * 60)
print("ANSATZ COMPARISON SUMMARY")
print("=" * 60)
for name, data in results.items():
    mae = np.mean(np.abs(data["energies_vqe"] - data["energies_fci"])) * 1000
    max_err = np.max(np.abs(data["energies_vqe"] - data["energies_fci"])) * 1000
    mean_d = np.mean(data["depths"])
    n_params = None  # computed during run
    print(f"{name:20s}: MAE={mae:.3f} mHa, Max={max_err:.3f} mHa, Avg depth={mean_d:.0f}")
