"""
P6 + H5: Interactive Streamlit Dashboard — Quantum Lens on Drug Reactions

Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Quantum Lens — Drug Reaction Entanglement",
    page_icon="🔬",
    layout="wide",
)

RESULTS_DIR = Path(__file__).parent / "results"

# ============================================================
# Load data
# ============================================================
@st.cache_data
def load_system(name, subdir, data_file):
    path = RESULTS_DIR / subdir / data_file
    if not path.exists():
        return None
    data = np.load(path)
    return {
        "name": name,
        "distances": data["distances"],
        "energies_hf": data["energies_hf"],
        "energies_vqe": data["energies_vqe"],
        "energies_fci": data["energies_fci"],
        "entanglement_total": data["entanglement_total"],
        "orbital_entropies": data["orbital_entropies"],
    }


SYSTEM_CONFIGS = [
    ("H₂ (H–H bond)", "h2_validation", "h2_scan_data.npz"),
    ("H₂O (O–H bond)", "h2o_scan", "h2o_scan_data.npz"),
    ("Drug Fragment — Formamide (N–H bond)", "drug_fragment", "drug_fragment_data.npz"),
]

systems = {}
for name, subdir, fname in SYSTEM_CONFIGS:
    s = load_system(name, subdir, fname)
    if s:
        systems[name] = s

if not systems:
    st.error("No scan data found. Run the scan scripts first (h2_validation.py, h2o_scan.py, drug_fragment_scan.py).")
    st.stop()


# ============================================================
# Header
# ============================================================
st.title("Quantum Lens on Drug Reactions")
st.markdown(
    "Mapping electron entanglement along bond-breaking pathways using "
    "VQE on a simulator. **Entanglement reveals the transition state.**"
)

# ============================================================
# System selector
# ============================================================
selected = st.selectbox("Select molecular system", list(systems.keys()), index=len(systems) - 1)
sys = systems[selected]

col_metric1, col_metric2, col_metric3, col_metric4 = st.columns(4)
max_err = np.max(np.abs(sys["energies_vqe"] - sys["energies_fci"]))
eq_idx = np.argmin(sys["energies_fci"])
dis_idx = len(sys["distances"]) - 1
ratio = sys["entanglement_total"][dis_idx] / max(sys["entanglement_total"][eq_idx], 1e-12)

col_metric1.metric("Scan Points", len(sys["distances"]))
col_metric2.metric("Max VQE Error", f"{max_err:.2e} Ha")
col_metric3.metric("Entanglement Ratio", f"{ratio:.1f}x")
col_metric4.metric("Qubits", "2 (after parity reduction)")


# ============================================================
# Interactive slider — walk along the reaction
# ============================================================
st.markdown("---")
st.subheader("Walk Along the Reaction Coordinate")

dist_idx = st.slider(
    "Bond distance index",
    0, len(sys["distances"]) - 1,
    value=eq_idx,
    format=f"Step %d",
)

d_val = sys["distances"][dist_idx]
e_val = sys["energies_vqe"][dist_idx]
s_val = sys["entanglement_total"][dist_idx]

col_a, col_b, col_c = st.columns(3)
col_a.metric("Distance", f"{d_val:.3f} Å")
col_b.metric("VQE Energy", f"{e_val:.6f} Ha")
col_c.metric("Total Entanglement", f"{s_val:.4f}")


# ============================================================
# Main plot: Energy + Entanglement overlay (Plotly interactive)
# ============================================================
st.subheader("Energy and Entanglement Along Dissociation")

fig = make_subplots(specs=[[{"secondary_y": True}]])

# FCI energy
fig.add_trace(
    go.Scatter(x=sys["distances"], y=sys["energies_fci"],
               mode="lines", name="FCI Energy",
               line=dict(color="black", width=2)),
    secondary_y=False,
)

# VQE energy
fig.add_trace(
    go.Scatter(x=sys["distances"], y=sys["energies_vqe"],
               mode="markers", name="VQE Energy",
               marker=dict(color="red", size=8)),
    secondary_y=False,
)

# HF energy
fig.add_trace(
    go.Scatter(x=sys["distances"], y=sys["energies_hf"],
               mode="lines", name="Hartree-Fock",
               line=dict(color="blue", width=1.5, dash="dash")),
    secondary_y=False,
)

# Entanglement
fig.add_trace(
    go.Scatter(x=sys["distances"], y=sys["entanglement_total"],
               mode="lines+markers", name="Total Entanglement",
               line=dict(color="green", width=2.5),
               marker=dict(color="green", size=6, symbol="square")),
    secondary_y=True,
)

# Current position marker
fig.add_trace(
    go.Scatter(x=[d_val], y=[e_val],
               mode="markers", name="Current Position",
               marker=dict(color="orange", size=16, symbol="star",
                           line=dict(width=2, color="black")),
               showlegend=True),
    secondary_y=False,
)

fig.update_xaxes(title_text="Bond Distance (Å)", title_font_size=14)
fig.update_yaxes(title_text="Energy (Hartree)", secondary_y=False, title_font_size=14)
fig.update_yaxes(title_text="Total Orbital Entanglement", secondary_y=True,
                 title_font_size=14, color="green")

fig.update_layout(
    height=500,
    legend=dict(x=0.6, y=0.5),
    margin=dict(t=30),
)

st.plotly_chart(fig, use_container_width=True)


# ============================================================
# Per-orbital entropy
# ============================================================
st.subheader("Per-Orbital Entropy")

col_orb1, col_orb2 = st.columns([2, 1])

with col_orb1:
    fig_orb = go.Figure()
    n_orb = sys["orbital_entropies"].shape[1]
    orb_names = [f"Orbital {i}" for i in range(n_orb)]

    for i in range(n_orb):
        fig_orb.add_trace(
            go.Scatter(x=sys["distances"], y=sys["orbital_entropies"][:, i],
                       mode="lines+markers", name=orb_names[i],
                       marker=dict(size=5))
        )

    # Current position
    fig_orb.add_vline(x=d_val, line_dash="dash", line_color="orange", line_width=2)

    fig_orb.update_xaxes(title_text="Bond Distance (Å)")
    fig_orb.update_yaxes(title_text="Single-Orbital Entropy")
    fig_orb.update_layout(height=350, margin=dict(t=10))
    st.plotly_chart(fig_orb, use_container_width=True)

with col_orb2:
    st.markdown("**Orbital Entropies at Current Distance**")
    for i in range(n_orb):
        val = sys["orbital_entropies"][dist_idx, i]
        st.progress(min(val / 2.0, 1.0), text=f"Orbital {i}: S = {val:.4f}")

    st.markdown(f"""
    **Interpretation:**
    - S ≈ 0: orbital fully occupied or empty (classical)
    - S ≈ 2.0: maximally entangled (half-occupied)
    - Current total: **{s_val:.4f}**
    """)


# ============================================================
# Entanglement heatmap comparison: equilibrium vs stretched
# ============================================================
st.subheader("Orbital Correlation: Equilibrium vs Stretched")

col_h1, col_h2 = st.columns(2)

def make_heatmap_from_entropies(orb_ent, title):
    """Build a mutual information proxy heatmap from orbital entropies."""
    n = len(orb_ent)
    mi = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                mi[i, j] = orb_ent[i] + orb_ent[j]  # pure state: S(i,j)=0
    labels = [f"Orb {i}" for i in range(n)]

    fig_hm = go.Figure(data=go.Heatmap(
        z=mi, x=labels, y=labels,
        colorscale="YlOrRd",
        text=[[f"{mi[i,j]:.2f}" for j in range(n)] for i in range(n)],
        texttemplate="%{text}",
        textfont={"size": 14},
    ))
    fig_hm.update_layout(title=title, height=300, margin=dict(t=40, b=20))
    return fig_hm

with col_h1:
    st.plotly_chart(
        make_heatmap_from_entropies(
            sys["orbital_entropies"][eq_idx],
            f"Equilibrium (d = {sys['distances'][eq_idx]:.2f} Å)"
        ),
        use_container_width=True,
    )

with col_h2:
    st.plotly_chart(
        make_heatmap_from_entropies(
            sys["orbital_entropies"][dist_idx],
            f"Current (d = {d_val:.2f} Å)"
        ),
        use_container_width=True,
    )


# ============================================================
# Cross-system comparison
# ============================================================
if len(systems) > 1:
    st.markdown("---")
    st.subheader("Cross-System Comparison")

    fig_comp = go.Figure()
    for name, s in systems.items():
        # Normalize distances to [0, 1] for comparison
        d_norm = (s["distances"] - s["distances"].min()) / (s["distances"].max() - s["distances"].min())
        s_norm = s["entanglement_total"] / s["entanglement_total"].max()
        fig_comp.add_trace(
            go.Scatter(x=d_norm, y=s_norm, mode="lines+markers",
                       name=name, marker=dict(size=5))
        )

    fig_comp.update_xaxes(title_text="Normalized Reaction Coordinate (0 = eq, 1 = dissoc)")
    fig_comp.update_yaxes(title_text="Normalized Entanglement")
    fig_comp.update_layout(height=400, margin=dict(t=10))
    st.plotly_chart(fig_comp, use_container_width=True)

    st.markdown("""
    All three systems show entanglement tracking where classical methods break down.
    H₂ and H₂O exhibit smooth sigmoid growth. The drug fragment shows a sharp transition
    — entanglement stays near zero while HF works, then spikes at the onset of bond breaking.
    This consistency supports the hypothesis that **orbital entanglement is a marker of
    bond-breaking transition states**.
    """)


# ============================================================
# Technical details (collapsible)
# ============================================================
with st.expander("Technical Details"):
    st.markdown(f"""
    **Algorithm:** VQE (Variational Quantum Eigensolver) with UCCSD ansatz

    **Qubit mapping:** ParityMapper with 2-qubit reduction → 2 qubits for (2e, 2o) active space

    **Entanglement metric:** Single-orbital entropy (sum over spin channels) from 1-RDM:
    `S(i) = -n_α log₂(n_α) - (1-n_α) log₂(1-n_α) + (same for β)`
    For singlet states, this equals 2× the von Neumann entropy of the orbital subsystem.

    **Software stack:** Qiskit 1.3.2 + Qiskit Nature 0.7.2 + PySCF 2.12.1

    **Basis set:** STO-3G (minimal, sufficient for qualitative entanglement trends)

    **Current system:** {selected}
    - Scan: {len(sys['distances'])} points, {sys['distances'][0]:.2f} – {sys['distances'][-1]:.2f} Å
    - Max VQE error: {max_err:.2e} Hartree
    - Active space orbitals: {n_orb}
    """)
