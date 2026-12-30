"""Publication-quality plotting for energy scans and entanglement analysis."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_energy_curves(result, save_path=None):
    """Plot HF vs VQE vs FCI energy curves.

    Args:
        result: ScanResult object
        save_path: optional path to save the figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(result.distances, result.energies_hf, "b--", linewidth=1.5, label="Hartree-Fock")
    ax.plot(result.distances, result.energies_vqe, "ro", markersize=6, label="VQE (UCCSD)")
    ax.plot(result.distances, result.energies_fci, "k-", linewidth=1.5, label="Exact (FCI)")

    title = "Ground State Energy — VQE vs Classical Methods"
    if result.molecule_name:
        title = f"{result.molecule_name} {title}"

    xlabel = "Bond Distance (Å)"
    if result.bond_label:
        xlabel = f"{result.bond_label} Distance (Å)"

    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel("Energy (Hartree)", fontsize=14)
    ax.set_title(title, fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=12)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    return fig


def plot_entanglement_overlay(result, save_path=None):
    """Dual y-axis plot with energy (left) and entanglement (right).

    Args:
        result: ScanResult object
        save_path: optional path to save the figure
    """
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    ax1.plot(result.distances, result.energies_fci, "k-", linewidth=1.5, label="FCI Energy")
    ax1.plot(result.distances, result.energies_vqe, "ro", markersize=5, label="VQE Energy")

    xlabel = "Bond Distance (Å)"
    if result.bond_label:
        xlabel = f"{result.bond_label} Distance (Å)"
    ax1.set_xlabel(xlabel, fontsize=14)
    ax1.set_ylabel("Energy (Hartree)", fontsize=14, color="black")
    ax1.tick_params(axis="y", labelcolor="black", labelsize=12)
    ax1.tick_params(axis="x", labelsize=12)

    ax2.plot(result.distances, result.entanglement_total, "g-s",
             linewidth=2, markersize=5, label="Total Entanglement")
    ax2.set_ylabel("Total Orbital Entanglement", fontsize=14, color="green")
    ax2.tick_params(axis="y", labelcolor="green", labelsize=12)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=12, loc="center right")

    title = "Energy and Orbital Entanglement Along Dissociation"
    if result.molecule_name:
        title = f"{result.molecule_name} {title}"
    ax1.set_title(title, fontsize=16)
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    return fig


def plot_orbital_entropies(result, orbital_labels=None, save_path=None):
    """Plot per-orbital entropy along the scan.

    Args:
        result: ScanResult object
        orbital_labels: optional list of labels for each orbital
        save_path: optional path to save the figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    n_orb = result.orbital_entropies.shape[1]

    for i in range(n_orb):
        label = orbital_labels[i] if orbital_labels else f"Orbital {i}"
        ax.plot(result.distances, result.orbital_entropies[:, i],
                "-o", markersize=4, label=label)

    xlabel = "Bond Distance (Å)"
    if result.bond_label:
        xlabel = f"{result.bond_label} Distance (Å)"
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel("Single-Orbital Entropy", fontsize=14)

    title = "Per-Orbital Entanglement Along Dissociation"
    if result.molecule_name:
        title = f"{result.molecule_name} {title}"
    ax.set_title(title, fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=12)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    return fig


def plot_entanglement_heatmap(mutual_info, orbital_labels=None, title="", save_path=None):
    """Plot mutual information heatmap between orbital pairs.

    Args:
        mutual_info: mutual information matrix (n_orb x n_orb)
        orbital_labels: optional list of labels for each orbital
        title: plot title
        save_path: optional path to save the figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    n_orb = mutual_info.shape[0]
    labels = orbital_labels or [f"Orb {i}" for i in range(n_orb)]

    im = ax.imshow(mutual_info, cmap="YlOrRd", interpolation="nearest")
    ax.set_xticks(range(n_orb))
    ax.set_yticks(range(n_orb))
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_yticklabels(labels, fontsize=12)

    for i in range(n_orb):
        for j in range(n_orb):
            ax.text(j, i, f"{mutual_info[i, j]:.2f}",
                    ha="center", va="center", fontsize=11,
                    color="white" if mutual_info[i, j] > mutual_info.max() * 0.6 else "black")

    ax.set_title(title or "Orbital Mutual Information", fontsize=16)
    fig.colorbar(im, ax=ax, label="Mutual Information")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    return fig
