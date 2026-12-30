"""
R2: Larger Active Space — H2O with (4e, 4o) = 6 qubits
Compare entanglement profiles: (2e,2o) vs (4e,4o).
More orbitals means richer entanglement structure.
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from quantum_lens.pipeline import run_energy_scan
from quantum_lens.plotting import plot_energy_curves, plot_entanglement_overlay, plot_orbital_entropies

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).parent / "results" / "larger_active_space"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Same H2O geometry as h2o_scan.py
H_FIXED_X = 0.9584 * np.sin(np.radians(104.5))
H_FIXED_Z = 0.9584 * np.cos(np.radians(104.5))

ATOM_TEMPLATE = (
    f"O 0.0 0.0 0.0; "
    f"H {H_FIXED_X:.6f} 0.0 {H_FIXED_Z:.6f}; "
    f"H 0.0 0.0 {{d}}"
)

# Fewer points for (4e,4o) since it's slower (6 qubits)
DISTANCES = np.linspace(0.7, 3.0, 10)

print("Running H2O with (4e, 4o) active space — 6 qubits after parity mapping")
print("This will be slower than (2e, 2o)...\n")

result_4e4o = run_energy_scan(
    atom_template=ATOM_TEMPLATE,
    distances=DISTANCES,
    basis="sto-3g",
    max_vqe_iter=300,
    active_space=(4, 4),
    molecule_name="H₂O (4e,4o)",
    bond_label="O–H",
)

result_4e4o.save(OUTPUT_DIR / "h2o_4e4o_data.npz")

# Generate plots
plot_energy_curves(result_4e4o, save_path=OUTPUT_DIR / "h2o_4e4o_energy.png")
plot_entanglement_overlay(result_4e4o, save_path=OUTPUT_DIR / "h2o_4e4o_overlay.png")
plot_orbital_entropies(
    result_4e4o,
    orbital_labels=[f"Orbital {i}" for i in range(4)],
    save_path=OUTPUT_DIR / "h2o_4e4o_orbitals.png",
)

# Load (2e,2o) baseline for comparison
baseline_2e2o = np.load(Path(__file__).parent / "results" / "h2o_scan" / "h2o_scan_data.npz")

# Comparison plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Energy comparison
ax1.plot(baseline_2e2o["distances"], baseline_2e2o["energies_fci"], "b-", linewidth=1.5, label="FCI (2e,2o)")
ax1.plot(DISTANCES, result_4e4o.energies_fci, "r-", linewidth=1.5, label="FCI (4e,4o)")
ax1.plot(DISTANCES, result_4e4o.energies_vqe, "ro", markersize=6, label="VQE (4e,4o)")
ax1.set_xlabel("O–H Distance (Å)", fontsize=13)
ax1.set_ylabel("Energy (Hartree)", fontsize=13)
ax1.set_title("Active Space Scaling: Energy", fontsize=15)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# Entanglement comparison
ax2.plot(baseline_2e2o["distances"], baseline_2e2o["entanglement_total"], "b-s",
         markersize=5, linewidth=2, label="Total S (2e,2o)")
ax2.plot(DISTANCES, result_4e4o.entanglement_total, "r-o",
         markersize=5, linewidth=2, label="Total S (4e,4o)")
ax2.set_xlabel("O–H Distance (Å)", fontsize=13)
ax2.set_ylabel("Total Orbital Entanglement", fontsize=13)
ax2.set_title("Active Space Scaling: Entanglement", fontsize=15)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

fig.suptitle("H₂O: (2e,2o) vs (4e,4o) Active Space", fontsize=16, y=1.02)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "active_space_comparison.png", dpi=150, bbox_inches="tight")
print(f"\nComparison plot saved: {OUTPUT_DIR / 'active_space_comparison.png'}")

# Summary
max_err = np.max(np.abs(result_4e4o.energies_vqe - result_4e4o.energies_fci))
print(f"\n(4e,4o) Max VQE error: {max_err:.2e} Ha")
print(f"(4e,4o) Qubits: {result_4e4o.num_spatial_orbitals * 2 - 2} (after parity reduction)")
print(f"(4e,4o) Orbitals tracked: {result_4e4o.num_spatial_orbitals}")
print(f"All outputs in: {OUTPUT_DIR}")
