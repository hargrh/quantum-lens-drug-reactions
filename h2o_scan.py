"""
P4: H2O Scaling Test
Scan O-H bond stretch in water with (2e, 2o) active space.
One O-H bond is stretched while the other is fixed at equilibrium.
Tests multi-atom molecule handling and active space selection.
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from quantum_lens.pipeline import run_energy_scan
from quantum_lens.plotting import plot_energy_curves, plot_entanglement_overlay, plot_orbital_entropies

OUTPUT_DIR = Path(__file__).parent / "results" / "h2o_scan"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Water geometry: O at origin, one H fixed, one H stretched along z.
# Equilibrium O-H = 0.9584 Å, angle = 104.5°
# Fixed H position (rotated by 104.5° in xz plane)
H_FIXED_X = 0.9584 * np.sin(np.radians(104.5))  # ~0.929
H_FIXED_Z = 0.9584 * np.cos(np.radians(104.5))  # ~-0.240

# Template: stretch the second O-H bond along +z axis
ATOM_TEMPLATE = (
    f"O 0.0 0.0 0.0; "
    f"H {H_FIXED_X:.6f} 0.0 {H_FIXED_Z:.6f}; "
    f"H 0.0 0.0 {{d}}"
)

DISTANCES = np.linspace(0.7, 3.0, 15)  # stretched O-H distance in Å

result = run_energy_scan(
    atom_template=ATOM_TEMPLATE,
    distances=DISTANCES,
    basis="sto-3g",
    max_vqe_iter=200,
    active_space=(2, 2),  # (2 electrons, 2 orbitals) — the breaking O-H bond
    molecule_name="H₂O",
    bond_label="O–H",
)

result.save(OUTPUT_DIR / "h2o_scan_data.npz")

plot_energy_curves(result, save_path=OUTPUT_DIR / "h2o_energy_curves.png")
plot_entanglement_overlay(result, save_path=OUTPUT_DIR / "h2o_energy_entanglement_overlay.png")
plot_orbital_entropies(
    result,
    orbital_labels=["O-H σ (bonding)", "O-H σ* (antibonding)"],
    save_path=OUTPUT_DIR / "h2o_orbital_entropies.png",
)

print(f"\nAll outputs in: {OUTPUT_DIR}")
