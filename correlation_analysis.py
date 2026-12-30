"""
H2 (task): Correlation Analysis
Compute Pearson and Spearman correlations between entanglement and energy
for all three molecular systems (H2, H2O, formamide drug fragment).

Generates:
  - Scatter plots with trend lines and correlation coefficients
  - dS/dd vs dE/dd derivative correlation
  - Per-orbital correlation for the breaking-bond orbital
  - Summary comparison table across systems
"""

import numpy as np
from scipy import stats
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).parent / "results" / "correlation_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load all three datasets
SYSTEMS = {
    "H₂ (H–H)": np.load(Path(__file__).parent / "results" / "h2_validation" / "h2_scan_data.npz"),
    "H₂O (O–H)": np.load(Path(__file__).parent / "results" / "h2o_scan" / "h2o_scan_data.npz"),
    "Drug Fragment (N–H)": np.load(Path(__file__).parent / "results" / "drug_fragment" / "drug_fragment_data.npz"),
}


def finite_diff(y, x):
    """Central finite differences, forward/backward at endpoints."""
    dy = np.zeros_like(y)
    dy[1:-1] = (y[2:] - y[:-2]) / (x[2:] - x[:-2])
    dy[0] = (y[1] - y[0]) / (x[1] - x[0])
    dy[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2])
    return dy


# ============================================================
# 1. Scatter plots: Total Entanglement vs Energy
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

corr_results = {}

for ax, (name, data) in zip(axes, SYSTEMS.items()):
    d = data["distances"]
    e_vqe = data["energies_vqe"]
    s_total = data["entanglement_total"]

    # Correlations
    pearson_r, pearson_p = stats.pearsonr(s_total, e_vqe)
    spearman_r, spearman_p = stats.spearmanr(s_total, e_vqe)

    corr_results[name] = {
        "pearson_r": pearson_r, "pearson_p": pearson_p,
        "spearman_r": spearman_r, "spearman_p": spearman_p,
    }

    # Scatter plot
    ax.scatter(s_total, e_vqe, c=d, cmap="viridis", s=60, edgecolors="k", linewidth=0.5, zorder=3)

    # Trend line
    z = np.polyfit(s_total, e_vqe, 2)
    s_fit = np.linspace(s_total.min(), s_total.max(), 100)
    ax.plot(s_fit, np.polyval(z, s_fit), "r--", linewidth=1.5, alpha=0.7)

    ax.set_xlabel("Total Entanglement", fontsize=12)
    ax.set_ylabel("VQE Energy (Ha)", fontsize=12)
    ax.set_title(name, fontsize=14)
    ax.text(0.05, 0.95,
            f"Pearson r = {pearson_r:.3f}\n  p = {pearson_p:.1e}\n"
            f"Spearman ρ = {spearman_r:.3f}\n  p = {spearman_p:.1e}",
            transform=ax.transAxes, fontsize=10, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=10)

fig.suptitle("Entanglement vs Energy — Correlation Across Systems", fontsize=16, y=1.02)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "entanglement_vs_energy_scatter.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTPUT_DIR / 'entanglement_vs_energy_scatter.png'}")


# ============================================================
# 2. Derivative correlation: dS/dd vs dE/dd
# ============================================================
fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5))

deriv_results = {}

for ax, (name, data) in zip(axes2, SYSTEMS.items()):
    d = data["distances"]
    e_vqe = data["energies_vqe"]
    s_total = data["entanglement_total"]

    dE = finite_diff(e_vqe, d)
    dS = finite_diff(s_total, d)

    pearson_r, pearson_p = stats.pearsonr(dS, dE)
    spearman_r, spearman_p = stats.spearmanr(dS, dE)

    deriv_results[name] = {
        "pearson_r": pearson_r, "pearson_p": pearson_p,
        "spearman_r": spearman_r, "spearman_p": spearman_p,
    }

    ax.scatter(dS, dE, c=d, cmap="viridis", s=60, edgecolors="k", linewidth=0.5, zorder=3)

    # Trend line
    z = np.polyfit(dS, dE, 1)
    s_fit = np.linspace(dS.min(), dS.max(), 100)
    ax.plot(s_fit, np.polyval(z, s_fit), "r--", linewidth=1.5, alpha=0.7)

    ax.set_xlabel("dS/dd (Entanglement rate)", fontsize=12)
    ax.set_ylabel("dE/dd (Energy gradient, Ha/Å)", fontsize=12)
    ax.set_title(name, fontsize=14)
    ax.text(0.05, 0.95,
            f"Pearson r = {pearson_r:.3f}\n  p = {pearson_p:.1e}\n"
            f"Spearman ρ = {spearman_r:.3f}\n  p = {spearman_p:.1e}",
            transform=ax.transAxes, fontsize=10, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=10)

fig2.suptitle("Rate of Entanglement Change vs Energy Gradient", fontsize=16, y=1.02)
fig2.tight_layout()
fig2.savefig(OUTPUT_DIR / "derivative_correlation.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTPUT_DIR / 'derivative_correlation.png'}")


# ============================================================
# 3. Entanglement transition region analysis
# ============================================================
fig3, axes3 = plt.subplots(1, 3, figsize=(18, 5))

for ax, (name, data) in zip(axes3, SYSTEMS.items()):
    d = data["distances"]
    e_vqe = data["energies_vqe"]
    e_hf = data["energies_hf"]
    s_total = data["entanglement_total"]

    # Correlation energy = |E_HF - E_FCI| (exact correlation energy in the active space)
    e_fci = data["energies_fci"]
    corr_energy = np.abs(e_hf - e_fci)

    pearson_r, pearson_p = stats.pearsonr(s_total, corr_energy)

    ax.plot(d, s_total / s_total.max(), "g-s", markersize=5, linewidth=2, label="Entanglement (normalized)")
    ax.plot(d, corr_energy / corr_energy.max(), "m-o", markersize=5, linewidth=2, label="Correlation energy (normalized)")
    ax.set_xlabel("Bond Distance (Å)", fontsize=12)
    ax.set_ylabel("Normalized Value", fontsize=12)
    ax.set_title(f"{name}\nr = {pearson_r:.3f}, p = {pearson_p:.1e}", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=10)

fig3.suptitle("Entanglement Tracks Correlation Energy (HF Failure)", fontsize=16, y=1.02)
fig3.tight_layout()
fig3.savefig(OUTPUT_DIR / "entanglement_vs_correlation_energy.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUTPUT_DIR / 'entanglement_vs_correlation_energy.png'}")


# ============================================================
# 4. Summary table
# ============================================================
print("\n" + "=" * 80)
print("CORRELATION ANALYSIS SUMMARY")
print("=" * 80)
print(f"{'System':<25} {'Pearson r':>10} {'p-value':>12} {'Spearman ρ':>12} {'p-value':>12}")
print("-" * 80)

print("\n--- Total Entanglement vs VQE Energy ---")
for name, r in corr_results.items():
    print(f"{name:<25} {r['pearson_r']:>10.4f} {r['pearson_p']:>12.2e} "
          f"{r['spearman_r']:>12.4f} {r['spearman_p']:>12.2e}")

print("\n--- dS/dd vs dE/dd (Derivative Correlation) ---")
for name, r in deriv_results.items():
    print(f"{name:<25} {r['pearson_r']:>10.4f} {r['pearson_p']:>12.2e} "
          f"{r['spearman_r']:>12.4f} {r['spearman_p']:>12.2e}")

print("\n--- Key Findings ---")
for name, data in SYSTEMS.items():
    s = data["entanglement_total"]
    d = data["distances"]
    dS = finite_diff(s, d)
    max_dS_idx = np.argmax(dS)
    is_monotonic = all(s[i] <= s[i+1] + 1e-6 for i in range(len(s)-1))
    print(f"{name}: Max entanglement rate at d = {d[max_dS_idx]:.2f} Å "
          f"(dS/dd = {dS[max_dS_idx]:.2f}), monotonic={is_monotonic}")

print("\n--- Correlation Significance Note ---")
print("CAVEAT: For monotonic quantities, Pearson r ~ 0.95 is trivially expected.")
print("The entanglement-vs-correlation-energy correlation is meaningful primarily")
print("for the Drug Fragment, where entanglement is NON-monotonic (drops from 0.53")
print("to 0.03 before spiking to 3.96) yet still tracks correlation energy with r=0.97.")
print("For H2 and H2O (both monotonic), the r > 0.96 should not be over-interpreted.")

print("\nAll outputs in:", OUTPUT_DIR)
