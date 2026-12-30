"""Entanglement metrics computed from VQE statevectors."""

import numpy as np
from qiskit.quantum_info import Statevector
from qiskit_nature.second_q.operators import FermionicOp


def compute_1rdm(statevector, num_spatial_orbitals, mapper):
    """Compute the 1-electron reduced density matrix from a statevector.

    Elements: gamma_pq = <psi| a†_p a_q |psi>
    The diagonal gives orbital occupation numbers.

    Args:
        statevector: numpy array or Statevector object
        num_spatial_orbitals: number of spatial orbitals in the active space
        mapper: the qubit mapper used for VQE (must match)

    Returns:
        Complex matrix of shape (2*num_spatial_orbitals, 2*num_spatial_orbitals)
    """
    n_so = num_spatial_orbitals
    n_spin = 2 * n_so
    rdm1 = np.zeros((n_spin, n_spin), dtype=complex)
    sv = Statevector(statevector)

    for p in range(n_spin):
        for q in range(n_spin):
            ferm_op = FermionicOp({f"+_{p} -_{q}": 1.0}, num_spin_orbitals=n_spin)
            qubit_op = mapper.map(ferm_op)
            rdm1[p, q] = sv.expectation_value(qubit_op)

    return rdm1


def orbital_entropy(rdm1, num_spatial_orbitals):
    """Compute single-orbital entropy from 1-RDM.

    For each spatial orbital i, reads alpha and beta spin-orbital occupations
    and computes: S(i) = sum over spin of -n*log2(n) - (1-n)*log2(1-n)

    For singlet states in (2e, 2o), this equals 2x the true single-orbital
    von Neumann entropy (alpha and beta channels are identical by spin symmetry).

    At equilibrium (n~1 or ~0): S ~ 0 (low entanglement)
    At dissociation (n~0.5): S ~ 1 per spin channel, S(i) ~ 2 total (max entanglement)

    Args:
        rdm1: 1-RDM from compute_1rdm
        num_spatial_orbitals: number of spatial orbitals

    Returns:
        Array of single-orbital entropies, shape (num_spatial_orbitals,)
    """
    n_so = num_spatial_orbitals
    entropies = np.zeros(n_so)

    for i in range(n_so):
        n_alpha = np.real(rdm1[i, i])
        n_beta = np.real(rdm1[i + n_so, i + n_so])

        for n in [n_alpha, n_beta]:
            n = np.clip(n, 1e-12, 1 - 1e-12)
            entropies[i] += -n * np.log2(n) - (1 - n) * np.log2(1 - n)

    return entropies


def total_entanglement(entropies):
    """Total orbital entanglement = sum of single-orbital entropies."""
    return np.sum(entropies)


def mutual_information(rdm1, num_spatial_orbitals):
    """Compute mutual information between orbital pairs from 1-RDM.

    I(i,j) = S(i) + S(j) - S(i,j)

    For a pure state of the total system, S(total) = 0. When the system has
    exactly 2 spatial orbitals, the two-orbital subsystem IS the total system,
    so S(i,j) = 0 and I(i,j) = S(i) + S(j).

    NOTE: This formula is only valid for (2e, 2o) active spaces where the
    2 orbitals span the entire system. For larger active spaces, the 2-RDM
    is needed to compute S(i,j) properly.

    Args:
        rdm1: 1-RDM
        num_spatial_orbitals: number of spatial orbitals (must be 2)

    Returns:
        Mutual information matrix of shape (num_spatial_orbitals, num_spatial_orbitals)

    Raises:
        ValueError: if num_spatial_orbitals != 2
    """
    n_so = num_spatial_orbitals
    if n_so != 2:
        raise ValueError(
            f"mutual_information currently only supports (2e, 2o) systems "
            f"(got {n_so} spatial orbitals). For larger active spaces, the "
            f"2-RDM is needed to compute S(i,j)."
        )
    s = orbital_entropy(rdm1, n_so)
    mi = np.zeros((n_so, n_so))
    for i in range(n_so):
        for j in range(n_so):
            if i != j:
                mi[i, j] = s[i] + s[j]  # pure state with 2 orbitals: S(i,j) = 0
    return mi
