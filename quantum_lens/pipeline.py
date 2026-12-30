"""Reusable VQE energy scan pipeline for any molecule."""

import numpy as np
from dataclasses import dataclass

from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.mappers import ParityMapper
from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock
from qiskit_nature.second_q.algorithms import GroundStateEigensolver
from qiskit_algorithms import VQE, NumPyMinimumEigensolver
from qiskit_algorithms.optimizers import COBYLA
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import Statevector

from quantum_lens.entanglement import compute_1rdm, orbital_entropy, total_entanglement


@dataclass
class ScanResult:
    """Results from a VQE energy scan."""
    distances: np.ndarray
    energies_hf: np.ndarray
    energies_vqe: np.ndarray
    energies_fci: np.ndarray
    entanglement_total: np.ndarray
    orbital_entropies: np.ndarray
    num_spatial_orbitals: int
    molecule_name: str = ""
    bond_label: str = ""

    def save(self, path):
        np.savez(
            path,
            distances=self.distances,
            energies_hf=self.energies_hf,
            energies_vqe=self.energies_vqe,
            energies_fci=self.energies_fci,
            entanglement_total=self.entanglement_total,
            orbital_entropies=self.orbital_entropies,
        )

    @staticmethod
    def load(path):
        data = np.load(path)
        return ScanResult(
            distances=data["distances"],
            energies_hf=data["energies_hf"],
            energies_vqe=data["energies_vqe"],
            energies_fci=data["energies_fci"],
            entanglement_total=data["entanglement_total"],
            orbital_entropies=data["orbital_entropies"],
            num_spatial_orbitals=data["orbital_entropies"].shape[1],
        )


def make_atom_string(template, distance):
    """Fill a geometry template with a variable distance.

    The template uses {d} as a placeholder for the scanned distance.
    Example: "H 0 0 0; H 0 0 {d}" -> "H 0 0 0; H 0 0 1.5"
    """
    return template.format(d=distance)


def run_energy_scan(
    atom_template,
    distances,
    basis="sto-3g",
    max_vqe_iter=150,
    active_space=None,
    molecule_name="",
    bond_label="",
):
    """Run a VQE energy scan over a range of bond distances.

    Args:
        atom_template: PySCF atom string with {d} placeholder for the scanned coordinate.
            Example: "H 0 0 0; H 0 0 {d}"
        distances: array of distances to scan (Angstroms)
        basis: basis set (default "sto-3g")
        max_vqe_iter: maximum VQE optimizer iterations
        active_space: tuple (num_electrons, num_orbitals) for active space selection,
            or None to use the full space from the driver
        molecule_name: label for output
        bond_label: label for the bond being scanned

    Returns:
        ScanResult with all energies and entanglement data
    """
    print("=" * 60)
    print(f"Energy Scan: {molecule_name or atom_template}")
    print(f"Distances: {len(distances)} points, {distances[0]:.2f} – {distances[-1]:.2f} Å")
    print(f"Basis: {basis}")
    if active_space:
        print(f"Active space: ({active_space[0]}e, {active_space[1]}o)")
    print("=" * 60)

    energies_hf = []
    energies_vqe = []
    energies_fci = []
    ent_total = []
    orb_ent_list = []

    for idx, d in enumerate(distances):
        print(f"[{idx+1:2d}/{len(distances)}] d = {d:.4f} Å ... ", end="", flush=True)

        atom_str = make_atom_string(atom_template, d)

        # Build problem from PySCF
        driver = PySCFDriver(atom=atom_str, basis=basis)
        problem = driver.run()

        # Apply active space transformer if specified
        if active_space:
            from qiskit_nature.second_q.transformers import ActiveSpaceTransformer
            transformer = ActiveSpaceTransformer(
                num_electrons=active_space[0],
                num_spatial_orbitals=active_space[1],
            )
            problem = transformer.transform(problem)

        mapper = ParityMapper(num_particles=problem.num_particles)
        num_spatial = problem.num_spatial_orbitals

        # HF energy
        hf_energy = problem.reference_energy
        energies_hf.append(hf_energy)

        # FCI (exact)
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
        vqe = VQE(StatevectorEstimator(), ansatz, COBYLA(maxiter=max_vqe_iter))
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
        distances=np.array(distances),
        energies_hf=np.array(energies_hf),
        energies_vqe=np.array(energies_vqe),
        energies_fci=np.array(energies_fci),
        entanglement_total=np.array(ent_total),
        orbital_entropies=np.array(orb_ent_list),
        num_spatial_orbitals=num_spatial,
        molecule_name=molecule_name,
        bond_label=bond_label,
    )

    # Print summary
    max_err = np.max(np.abs(result.energies_vqe - result.energies_fci))
    eq_idx = np.argmin(result.energies_fci)
    dis_idx = len(distances) - 1
    print(f"\nMax VQE error: {max_err:.2e} Ha")
    print(f"Entanglement: {result.entanglement_total[eq_idx]:.4f} (eq) -> "
          f"{result.entanglement_total[dis_idx]:.4f} (dissoc)")

    return result
