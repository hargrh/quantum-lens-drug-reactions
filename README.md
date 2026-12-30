<picture><source media="(prefers-color-scheme: dark) and (max-width: 640px), (prefers-color-scheme: dark) and (min-width: 768px) and (max-width: 940px)" srcset="docs/banner-narrow-dark.svg"><source media="(max-width: 640px), (min-width: 768px) and (max-width: 940px)" srcset="docs/banner-narrow-light.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/banner-dark.svg"><img src="docs/banner-light.svg" alt="Quantum Lens on Drug Reactions. A personal project to learn quantum chemistry, simulation only, April to May 2026." width="100%"></picture>

**When a chemical bond breaks, do the electrons become more entangled, and does that track how wrong a simple chemistry method gets?**
I explored this in spring 2026 as a personal project, to learn quantum chemistry. Everything ran in simulation on three small molecules.

**[Open the dashboard code](app.py)** · **[See all saved plots](results/)** · [Back to my profile](https://github.com/hargrh)

## What I found

Each molecule had one bond stretched in 15 steps. At each step the project compared two numbers: how entangled the orbitals were, and how far the simple method (Hartree-Fock) was from the exact energy.

| Molecule | Bond stretched | Energy error of the quantum method (mHa, a small unit of energy) | Rise in entanglement | How closely the two numbers move together (Pearson r) |
|---|---|---|---|---|
| Hydrogen (H2) | H-H | 0.60 mHa | 12 times | 0.963 |
| Water (H2O) | O-H | 1.64 mHa | 83 times | 0.961 |
| Formamide, a small piece like part of a drug molecule | N-H | 1.36 mHa | 7.5 times | 0.966 |

<img src="docs/entanglement-vs-correlation.png" alt="Three panels, one each for H2, H2O and formamide. In each, entanglement and correlation energy both rise as the bond distance grows." width="720">

*Entanglement (green) and the error of the simple method (purple), each scaled from 0 to 1. For hydrogen both rise smoothly. For water and formamide both stay flat and then jump at one bond length.*

## How it works

1. **Set up the molecule.** PySCF runs the simple method and picks the two electrons and two orbitals of the bond being stretched.
2. **Find the lowest energy.** Qiskit Nature turns that into a two-qubit problem, and a VQE with a UCCSD circuit solves it on a simulator.
3. **Measure entanglement.** The orbital entropy is worked out from the simulated quantum state at each bond length.
4. **Compare.** The entanglement curve is set against the correlation energy (exact energy minus the simple method's energy), and a Pearson correlation is computed. A Streamlit dashboard shows the curves.

## Limits

- **Simulation only.** Nothing ran on a real quantum computer. The script named `hardware_validation.py` was run in its simulator mode, and its saved results record a simulator.
- **Tiny models.** Two electrons in two orbitals, in the smallest standard basis set (STO-3G). A classical computer solves these exactly in no time.
- **Not drug discovery.** Formamide is a small stand-in for one bond in a drug. No real drug, enzyme or solvent was modeled, and nothing here was tested against lab data.
- **Not a new idea.** Orbital entanglement along bond breaking has been studied since the 2000s. The measure used here also counts ordinary correlation, not only quantum entanglement.
- **The r values are the project's own.** They come from 15 points per molecule and have not been reviewed or published. For water and formamide the high r mostly reflects one shared jump, not a smooth trend.
- **AI help.** AI tools helped write the code. I did this to learn the topic.

## What is in this repo

| Folder or file | What it is |
|---|---|
| `quantum_lens/` | Shared code: the scan pipeline, the entanglement measures and the plots |
| `h2_validation.py`, `h2o_scan.py`, `drug_fragment_scan.py` | The three bond-stretching scans |
| `correlation_analysis.py` | Computes the Pearson correlations from the saved scan data |
| `hardware_validation.py` | Re-runs five bond lengths. Only its simulator mode was used |
| `reach_r1` to `reach_r4` scripts | Extra tries: simulated noise, a larger orbital set for water, a second circuit type, two more bonds |
| `app.py` | The Streamlit dashboard |
| `requirements.txt` | The Python packages needed |
| `results/` | Saved data (`.npz`) and plots (`.png`) for every script |

## Run it

PySCF needs Linux. On Windows, use WSL Ubuntu with Python 3.10 or newer.

```
pip install -r requirements.txt

python3 h2_validation.py
python3 h2o_scan.py
python3 drug_fragment_scan.py
python3 correlation_analysis.py
streamlit run app.py
```

To try the hardware script without an IBM Quantum account, run `python3 hardware_validation.py --dry-run`.

## About

Harry Hargreaves. A personal project, April to May 2026.
