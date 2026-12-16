# Subthreshold CMOS: from I–V curves to regeneration and delay

A self-paced course, in eight Jupyter notebooks, on the physics of digital logic at
ultra-low supply voltages. It starts from the subthreshold transistor I–V curve and works
up to approximate descriptions of a CMOS inverter's **failure probability** and
**switching delay**, the **energy–reliability tradeoff** that sets the best supply
voltage, and **models of interconnect**.

It is written for an undergraduate in engineering or physics who has taken differential
equations, circuits and introductory physics, but has no background in analog or
transistor-level design. It prepares a reader to work through two research papers on
energy–reliability tradeoffs in low-voltage CMOS (see [Papers](#papers)). Each module ends
by pointing to the sections of those papers it has prepared them for.

## How it works

Every module combines three kinds of work:

* **Pen-and-paper problems.** Derivations kept to undergraduate level. Where the papers
  use a technique the reader probably hasn't seen, such as expanding in a small
  parameter or matching inner and outer solutions, the notebook introduces it with a
  warm-up first.
* **Code problems.** Each one gives the function signature and docstring to implement.
  An automatic check follows, so the reader knows at once whether the answer is right.
* **Simulation checks.** Formulas derived on paper are compared with circuit
  simulations from [`project_ekv`](https://github.com/reserach-12344321/project_ekv), a Monte Carlo simulator for
  subthreshold circuits. The comparisons are framed as experiments, not answer keys.

## Modules

| # | Notebook | Main idea | Paper sections it prepares you for |
|---|---|---|---|
| 0 | `m0_motivation` | Why low voltage: $E \propto CV_{dd}^2$, dimensionless units, the road map | [RU] main text pp. 1–4; [SD] introduction |
| 1 | `m1_transistor` | The subthreshold transistor as a voltage-controlled current source | [SD] SM Sec. A, A.1 |
| 2 | `m2_variation` | Threshold variation, log-normal currents, Gaussian tails | [SD] Eqs. 7–8, B19–B20; [RU] Eqs. 1–2 |
| 3 | `m3_inverter` | The inverter ODE, its transfer curve, gain, and restoration | [RU] SM C.1 (Eq. C4); [SD] SM B.1 (Eq. B3) |
| 4 | `m4_regeneration` | The regeneration condition and the inverter failure probability $P_g$ | [SD] SM B.1 (Eqs. B6–B21), main-text Eq. 3 |
| 5 | `m5_delay` | Switching dynamics, delay, delay distributions, chains | [RU] SM C.1, D, E; main-text Eq. 7 |
| 6 | `m6_energy` | Charging vs. leakage energy, the optimal $V_{dd}$ | [RU] SM F; main-text Eqs. 4–9 |
| 7 | `m7_wires` | Distributed RC lines, when wire resistance matters, open research questions | [RU] main-text paragraph on interconnect; [SD] Eq. 3 |

Work through the modules in order, since each one builds on the notation and results of
the ones before. Modules 4 and 5 are the longest.

## Papers

The notation in the notebooks matches these papers exactly.

* **[SD]** T. McCourt, I. Fiete, N. Gershenfeld, I. Chuang, *Reliable arithmetic circuits
  using less reliable (sub-digital) logic.* <!-- TODO: link -->
* **[RU]** T. McCourt, I. R. Fiete, I. L. Chuang, *Energy–reliability tradeoffs at the
  limits of CMOS voltage scaling.* <!-- TODO: link -->

The notebooks don't reproduce the papers' supplementary material. They cite it by section
and equation number instead.

## Installation

You need Python 3.9 or later and a C++17 compiler (to build [`project_ekv`](https://github.com/reserach-12344321/project_ekv)).

```bash
git clone <this repository>
cd subthreshold_pset
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install git+https://github.com/reserach-12344321/project_ekv
```

## Using the notebooks

**To work the problems**, open the notebooks in `student/`:

```bash
jupyter lab student/m0_motivation.ipynb
```

In these notebooks, each solution has been replaced by a stub:
`raise NotImplementedError` in code cells, *Your answer here.* in markdown cells. Fill
in the stub, then run the check cell that follows it.

**To see worked solutions**, open the notebooks in `solutions/`. They have been run, so
every figure and check result is already in place. The `.html` copies there can be read
in a browser with nothing installed.

> **Disclaimer:** No person has ever checked these solutions. The code solutions pass the
> automatic checks in the notebooks, but those checks cover only some of each answer.
> The pen-and-paper derivations, the written explanations and any numbers not covered
> by a check could contain errors. Treat the solutions as a guide, not an answer key, and
> please open an issue if you find a mistake.

The notebooks import the shared helper module `pset_tools.py` from the repository root.
Run them from inside `student/` or `solutions/` (Jupyter does this when you open them),
or that import will fail.

## Repository layout

```
src/            notebook sources, as percent-format .py files (edit these)
student/        generated: solutions stripped, not executed
solutions/      generated: full solutions, executed, with HTML copies
pset_tools.py   simulator wrappers, schematics, plotting setup, answer checker
build.py        builds student/ and solutions/ from src/
```

## Rebuilding

The notebooks in `student/` and `solutions/` are generated from `src/`. To change a
module, edit its source and rebuild:

```bash
python build.py                          # all modules; runs the solutions (a few minutes)
python build.py m3_inverter --html       # one module, plus an HTML copy of its solutions
python build.py --no-exec                # regenerate without running (solutions lose their outputs)
```

In the source files, solutions are marked with `### BEGIN SOLUTION` / `### END SOLUTION`.
The student build replaces each marked region with a stub.

## License

Code is under the [MIT License](LICENSE). Course text and figures are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [`LICENSE`](LICENSE)
for which is which.
