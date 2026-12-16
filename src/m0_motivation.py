# %% [markdown]
# # Module 0 — Why run digital logic at a few $V_T$?
#
# **Goals.** By the end of this module you should be able to
#
# 1. explain why the energy of a digital operation scales as $C V_{dd}^2$, starting from an RC circuit;
# 2. estimate, on the back of an envelope, how much energy moving one bit down a wire costs at 1 V and at ~0.1 V;
# 3. say, qualitatively, why thermal noise is *not* what limits low-voltage logic (manufacturing variation is);
# 4. say what the rest of this problem set will build, and where it shows up in our papers.
#
# **You need** nothing beyond first-year physics and circuits. This module is light on purpose: read it, do the
# three short problems, then read the papers' introductions.
#
# > **In the papers.** This module is background for [RU] main text pp. 1–4 (the voltage-scaling gap, Fig. 1, and the
# > headline formula Eqs. 4–7) and for the introduction of [SD]. Read both after this module.

# %%
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent))   # makes pset_tools importable
import numpy as np
import matplotlib.pyplot as plt
import project_ekv as ekv
from project_ekv import Parameter as P
import pset_tools as pt
plt.style.use("default")   # white backgrounds, even in dark-themed editors like PyCharm
pt.setup_plots()          # a few readability tweaks on top

# %% [markdown]
# ## 0.1 Computing is charging capacitors
#
# Every wire in a chip, and every transistor gate hanging off it, is a small capacitor to ground. A logic 1 is a
# capacitor charged to $V_{dd}$; a logic 0 is one discharged to $0$. Flipping a bit means moving charge on or off a
# capacitor through a transistor acting as a switch. So the energy cost of computing is, to a first
# approximation, the energy cost of charging capacitors.
#
# ### Two circuit elements
#
# * A **resistor** is a conductor whose current is proportional to the voltage across it (**Ohm's law**):
#   $I = V/R$. The constant $R$ is its resistance, in ohms. A resistor carrying current $I$ dissipates power
#   $P = I V = I^2 R$ as heat.
# * A **capacitor** is two conductors separated by an insulator. It stores charge $Q = C V$ when the voltage across it
#   is $V$, where $C$ is its capacitance, in farads. Current into it changes its charge, so $I = dQ/dt = C\,dV/dt$.
#   Charging it to $V$ stores energy $\tfrac12 C V^2$.
#
# ### The RC circuit
#
# The simplest model of "flipping a bit" is the circuit below: at $t=0$ a switch connects a supply $V_{dd}$ to an
# uncharged capacitor $C$ through a resistor $R$.

# %%
pt.draw_rc()

# %% [markdown]
# The voltage across the resistor is $V_{dd} - V$, so by Ohm's law the current through it is $(V_{dd}-V)/R$. All of that
# current flows onto the capacitor, so
#
# $$ C\,\frac{dV}{dt} = \frac{V_{dd} - V}{R}, \qquad V(0) = 0. \tag{0.1}$$
#
# **Problem 0.1 [pen].**
#
# 1. Solve Eq. 0.1. What sets how fast the capacitor charges?
# 2. Find the current $I(t)$ that flows out of the supply.
# 3. The supply sits at the fixed voltage $V_{dd}$, so it delivers power $V_{dd}\,I(t)$. Integrate from $t=0$ to
#    $\infty$ to find the total energy the supply delivers.
# 4. How much of that energy ends up stored in the capacitor? Integrate $I^2R$ to find how much is dissipated in the
#    resistor, and check that the two add up.
# 5. Does your answer to part 3 depend on $R$? Explain physically why not.
# 6. Later the capacitor is discharged to ground through another resistor. How much energy is dissipated over one
#    full $0 \to 1 \to 0$ cycle?

# %% [markdown]
# ### BEGIN SOLUTION
# 1. Eq. 0.1 is linear and first-order: $V(t) = V_{dd}\left(1 - e^{-t/RC}\right)$. The time constant $RC$ sets the speed.
# 2. $I(t) = C\,dV/dt = \dfrac{V_{dd}}{R}\,e^{-t/RC}$.
# 3. $E_{supply} = \int_0^\infty V_{dd} I\,dt = \dfrac{V_{dd}^2}{R}\cdot RC = C V_{dd}^2$.
# 4. The capacitor stores $\tfrac12 C V_{dd}^2$. The resistor dissipates
#    $\int_0^\infty I^2 R\,dt = \dfrac{V_{dd}^2}{R}\cdot\dfrac{RC}{2} = \tfrac12 C V_{dd}^2$. Sum: $C V_{dd}^2$. ✓
# 5. No. A larger $R$ means a smaller current for a longer time, and the products cancel. More simply: the supply moves
#    charge $Q = C V_{dd}$ at the constant voltage $V_{dd}$, so it must deliver $Q V_{dd} = C V_{dd}^2$ whatever is in between.
# 6. Discharging dumps the stored $\tfrac12 C V_{dd}^2$ into the second resistor, so a full cycle dissipates $C V_{dd}^2$.
# ### END SOLUTION

# %% [markdown]
# **Problem 0.2 [code].** Turn your answers into code. The check integrates Eq. 0.1 and the supply power numerically
# (with `scipy`) for three resistances spanning a factor of 100 and compares them to your formulas.

# %%
from scipy.integrate import solve_ivp

def v_rc(t, R, C, Vdd):
    """Capacitor voltage of the RC circuit (Eq. 0.1) at time t."""
    ### BEGIN SOLUTION
    return Vdd * (1 - np.exp(-t / (R * C)))
    ### END SOLUTION


def supply_energy(C, Vdd):
    """Total energy delivered by the supply while charging C from 0 to Vdd."""
    ### BEGIN SOLUTION
    return C * Vdd**2
    ### END SOLUTION


C, Vdd = 1.0, 1.0                                    # any units; only ratios matter here
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for R in [0.1, 1.0, 10.0]:
    # state = (capacitor voltage, energy delivered by the supply so far)
    rhs = lambda t, s: [(Vdd - s[0]) / (R * C), Vdd * (Vdd - s[0]) / R]
    t_end = 20 * R * C
    ts = np.concatenate([[0.0], np.geomspace(1e-3, t_end, 400)])   # log-spaced, to see all three on one axis
    sol = solve_ivp(rhs, (0, t_end), [0.0, 0.0], t_eval=ts, rtol=1e-10, atol=1e-12)
    axs[0].plot(ts, sol.y[0], label=f"$R={R:g}$")
    axs[1].plot(ts, sol.y[1], label=f"$R={R:g}$")
    pt.check(f"V(t), R = {R:g}", v_rc(ts, R, C, Vdd), sol.y[0], rtol=1e-6, atol=1e-9)
    pt.check(f"supply energy, R = {R:g}", supply_energy(C, Vdd), sol.y[1][-1], rtol=1e-6)
for ax in axs:
    ax.set_xscale("log"); ax.set_xlim(1e-3, None); ax.set_xlabel("$t$"); ax.legend()
axs[0].set_ylabel("$V/V_{dd}$"); axs[1].set_ylabel(r"energy from supply / $C V_{dd}^2$")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 0.2 Any conductor will do
#
# You used Ohm's law to find $V(t)$ and $I(t)$, but the energy came out independent of $R$. In fact it does not depend
# on Ohm's law at all. Replace the resistor with **any** conductor: any two-terminal device whose current
# $I(V_{dd} - V)$ depends on the voltage across it, linearly or not. The circuit now obeys
#
# $$ C\,\frac{dV}{dt} = I(V_{dd} - V). \tag{0.2}$$
#
# We can't solve this without knowing the function $I(\cdot)$, but we don't need to. Eq. 0.2 says $I\,dt = C\,dV$, so
# change the integration variable from time to capacitor voltage. As $t$ runs from $0$ to $\infty$, $V$ runs from $0$
# to $V_{dd}$:
#
# $$ E_{supply} = \int_0^\infty V_{dd}\, I\, dt = V_{dd} \int_0^{V_{dd}} C\, dV = C V_{dd}^2, $$
#
# $$ E_{conductor} = \int_0^\infty (V_{dd} - V)\, I\, dt = C \int_0^{V_{dd}} (V_{dd} - V)\, dV = \tfrac12 C V_{dd}^2 . $$
#
# Time has dropped out, and with it every detail of the conductor. The I–V curve only sets *how fast* $V$ sweeps
# through the integral, not what the integral is. (The substitution needs $V$ to rise steadily from $0$ to $V_{dd}$.
# It does for any conductor that passes current from high voltage to low, which is every passive one.) Only the
# *waveform* $V(t)$, and so the speed, depends on what the conductor is.
#
# A transistor is exactly such a conductor, with a strongly nonlinear $I(V)$ that a third terminal (the gate) can
# turn on and off. Equations of the form "capacitance × rate of change of voltage = current through nonlinear
# conductors", like Eq. 0.2, govern every circuit in this course. With many nodes, $C$ becomes a matrix and $I$ a
# vector of currents. That is [SD] SM Eq. A1, and it is what `project_ekv` solves.
#
# ### Making it dimensionless
#
# `project_ekv` doesn't work in volts, farads and amps. It solves a version of Eq. 0.2 with the units taken out.
#
# The voltage scale is the **thermal voltage**
#
# $$ V_T = \frac{k_B T}{e} \approx 26 \text{ mV at room temperature.} $$
#
# It is the natural voltage scale for low-energy electronics: an electron crossing $V_T$ gains or loses about one
# thermal energy $k_B T$. Module 1 shows that transistor currents depend on voltage only through $V/V_T$. "A few $V_T$",
# as in this module's title, means roughly 0.1 V.
#
# For the other scales, pick any capacitance $C_0$ and any current $I_0$ you like. Together with $V_T$ they set a scale
# for every quantity, and dividing by those scales gives a pure number:
#
# | quantity | dimensionless version | unit |
# |---|---|---|
# | voltage | $U = V/V_T$ | $V_T$ |
# | capacitance | $c = C/C_0$ | $C_0$ |
# | current | $i = I/I_0$ | $I_0$ |
# | time | $\hat t = t\,/\,(C_0 V_T / I_0)$ | $C_0 V_T / I_0$ |
# | energy | $\hat E = E\,/\,(C_0 V_T^2)$ | $C_0 V_T^2$ |
#
# Substitute $C = C_0 c$, $V = V_T U$, $t = (C_0 V_T/I_0)\,\hat t$ and $I = I_0\, i$ into Eq. 0.2. Every $C_0$, $V_T$ and
# $I_0$ cancels:
#
# $$ c\,\frac{dU}{d\hat t} = i(U_{dd} - U). \tag{0.3}$$
#
# It is the same equation with no units left in it. The energy result becomes $\hat E_{supply} = c\, U_{dd}^2$.
#
# Why bother?
#
# * **The numbers are of order 1.** A 1 fF capacitor charged by 1 nA, in SI units, is $10^{-15}$ and $10^{-9}$.
#   Numbers like that are awkward for people and for ODE solvers.
# * **One simulation covers many circuits.** The answer in dimensionless units holds for *every* choice of $C_0$ and
#   $I_0$. You convert to physical units only at the end, by multiplying by the units in the table. For example, with
#   $C_0 = 1$ fF and $I_0 = 1$ nA, the time unit is $C_0 V_T/I_0 \approx 26$ ns and the energy unit is
#   $C_0 V_T^2 \approx 0.67$ aJ.
# * **The physics shows.** Voltages only ever matter relative to $V_T$ (Module 1), and $U$ makes that explicit.
#
# From here on, and in all code, we drop the hats and lowercase letters. $C$, $I$, $t$ and $E$ mean the dimensionless
# numbers, and $U$ is voltage in units of $V_T$. The `project_ekv` tutorial, Sec. 0, does the same change of variables
# for a general circuit.
#
# Below, a PMOS transistor (Module 1 explains how it works; for now it is a conductor that is "on" because its gate
# is held at $0$) charges a capacitor $C$ from $0$ to $V_{dd}$. We try three transistor strengths spanning a factor
# of 100. Everything is in the units of Eq. 0.3. **Before running the cell,** predict the energy delivered by the
# supply.
#
# Notice how different the waveform is from the RC curve: a transistor whose gate is held on behaves like a constant
# current source until the capacitor is within a few $V_T$ of $V_{dd}$ (you'll see why in Module 1).

# %%
C, Udd = 2.0, 6.0                    # capacitance [C_0] and supply [V_T]

strengths = np.array([0.1, 1.0, 10.0])                     # three PMOS strengths (a batch of 3 runs)
vdd, gnd, gate, out = (ekv.Node(s) for s in ("vdd", "gnd", "gate", "out"))
s_vdd, s_gnd, s_gate = (ekv.VoltageSource([n]) for n in (vdd, gnd, gate))
cc = ekv.CompiledCircuit([ekv.PMOS(vdd, out, gate, vdd, scale=P(strengths)),   # source, drain, gate, body
                          ekv.Capacitor([out, gnd], P(C)), s_vdd, s_gnd, s_gate])
sources = {s_vdd: P(Udd), s_gnd: P(0.0), s_gate: P(0.0)}
q0 = ekv.voltages_to_charges(cc, sources, {out: P(0.0)})
t_end = 40 * C / (strengths.min() * np.exp(Udd))            # long enough for the weakest switch
ts = np.concatenate([[0.0], np.logspace(np.log10(t_end) - 5, np.log10(t_end), 400)])   # log-spaced save times
energy = ekv.EnergySaveGroup(ts, [s_vdd])                  # energy from V_dd so far, at each time
v_out = ekv.VoltageSaveGroup(ts, [out])
res = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, t_end], sources), [energy, v_out], ekv.SolverSpec())

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for k, s in enumerate(strengths):
    axs[0].plot(ts, res[v_out][k, :, 0] / Udd, label=f"strength {s:g}")
    axs[1].plot(ts, res[energy][k, :, 0] / (C * Udd**2), label=f"strength {s:g}")
axs[0].set_xscale("log"); axs[1].set_xscale("log")
axs[0].set_xlabel(r"$t$ [$C_0 V_T / I_0$]"); axs[0].set_ylabel(r"$V_{out}/V_{dd}$"); axs[0].legend()
axs[1].set_xlabel(r"$t$ [$C_0 V_T / I_0$]"); axs[1].set_ylabel(r"energy from supply / $C V_{dd}^2$")
plt.tight_layout(); plt.show()

E_final = res[energy][:, -1, 0]
print("energy delivered [C_0 V_T^2]:", E_final.round(4), "  stored in C:", 0.5 * C * Udd**2)

# back to physical units, for one choice of scales
C0, I0, VT = 1e-15, 1e-9, pt.thermal_voltage(300.0)        # 1 fF, 1 nA, V_T in volts
print(f"with C_0 = 1 fF, I_0 = 1 nA: C = {C * C0 * 1e15:g} fF, V_dd = {Udd * VT * 1e3:.0f} mV, "
      f"energy = {E_final[0] * C0 * VT**2 * 1e18:.1f} aJ, time unit = {C0 * VT / I0 * 1e9:.1f} ns")
pt.check("supply energy through a transistor, all three strengths", supply_energy(C, Udd) * np.ones(3), E_final, rtol=1e-3)

# %% [markdown]
# The strong transistor finishes 100 times sooner than the weak one, but all three cost the same energy. The only lever
# on the energy is $C V_{dd}^2$. Capacitance is set by geometry and by how far bits travel, and chip designers
# already minimize it. That leaves $V_{dd}$, which enters **squared**.
#
# ## 0.3 What a bit on a wire costs
#
# **Problem 0.3 [pen + calculator].** On-chip wires have a capacitance of roughly $0.2$ fF per µm of length. Consider a
# 1 mm wire, a typical distance for moving data between a memory bank and an arithmetic unit.
#
# 1. What is its capacitance?
# 2. What energy is dissipated per $0\to1\to0$ cycle at $V_{dd} = 1$ V? At $V_{dd} = 0.12$ V ($\approx 4.6\,V_T$)?
# 3. By what factor does the lower voltage cut the energy?
#
# Then fill in the two functions below (SI units throughout); the cell prints your numbers.

# %%
def wire_capacitance(length_um):
    """Capacitance [F] of an on-chip wire of the given length [µm], at 0.2 fF per µm."""
    ### BEGIN SOLUTION
    return 0.2e-15 * length_um
    ### END SOLUTION


def cycle_energy(C, Vdd):
    """Energy [J] dissipated per 0 -> 1 -> 0 cycle when a capacitance C [F] is switched at supply Vdd [V]."""
    ### BEGIN SOLUTION
    return C * Vdd**2
    ### END SOLUTION


C_wire = wire_capacitance(1000)          # 1 mm
E_1V, E_low = cycle_energy(C_wire, 1.0), cycle_energy(C_wire, 0.12)
print(f"C_wire = {C_wire * 1e15:.0f} fF;  E(1 V) = {E_1V * 1e15:.1f} fJ;  E(0.12 V) = {E_low * 1e15:.2f} fJ;"
      f"  ratio = {E_1V / E_low:.0f}x")

# %% [markdown]
# A factor of ~70 is on the table, for logic *and* for wires. In today's AI accelerators most of the energy goes into
# moving data, not into arithmetic ([RU] main text), which is why your project (extending the theory to interconnect) matters.
#
# So why don't commercial chips run at 0.12 V? Lab chips have run logic at ~0.18 V since the early 2000s ([RU] Fig. 1).
# Two things go wrong as $V_{dd}$ drops toward a few $V_T$:
#
# * **Leakage grows exponentially.** An "off" transistor still conducts a little. Its off current is smaller than its
#   on current by a factor of about $e^{-V_{dd}/V_T}$ (Module 1). How fast a gate is in absolute terms depends on the
#   transistors you choose: a lower threshold voltage makes them faster, but it raises the leakage by the same factor,
#   so the off/on ratio stays the same. In every clock cycle most gates sit idle and leak, and a cycle lasts many gate
#   delays. Leakage energy per operation, relative to the $C V_{dd}^2$ of switching, therefore grows like
#   $e^{-V_{dd}/V_T}$ as $V_{dd}$ drops. Below some voltage, leakage costs more than the $C V_{dd}^2$ you saved. This
#   sets an optimal voltage (Module 6).
# * **Gates become unreliable.** Manufacturing variation makes every transistor's strength random (Module 2), with a
#   spread that does not shrink as $V_{dd}$ drops. At low $V_{dd}$ an unlucky gate can be too slow to meet the clock
#   (a *dynamic* error, Module 5) or so lopsided that it cannot restore logic levels at all (a *static* error,
#   Module 4).
#
# Our research program asks what happens if you **accept** some errors, as AI models may be able to tolerate,
# and how much energy that buys. Answering it requires formulas linking voltage, variation, error rate and energy.
# Deriving the simplest such formulas, for the simplest gate, is what this problem set is for.
#
# ## 0.4 What about noise?
#
# You might expect electrical noise to be the first thing that breaks at a few $V_T$. It isn't, and here is the idea
# in brief.
#
# Electrons in a conductor jiggle around thermally, so the charge on any capacitor fluctuates a little even when
# nothing is switching. Equivalently, the voltage on every node in a chip carries a small random component. A
# remarkably simple result from statistical physics (the *equipartition theorem*) says how big it is: a capacitor $C$
# at temperature $T$ has a random voltage of typical size
#
# $$ \delta V_{rms} = \sqrt{\frac{k_B T}{C}}, $$
#
# whatever circuit it is attached to. Small capacitors are noisy; big ones are quiet. It is convenient to compare $C$
# with the *thermal capacitance* $C_T = e^2/(k_B T) \approx 6$ aF at room temperature, because then
# $\delta V_{rms} = V_T\sqrt{C_T/C}$.
#
# Real nodes are much bigger than $C_T$. A logic gate's output is around $1$ fF, about $160\,C_T$, so its voltage
# jiggles by only $\sim 0.08\,V_T$ (2 mV). Our 1 mm wire is quieter still. A noise-induced error at $V_{dd} = 4\,V_T$
# would need a jiggle of about $2\,V_T$, some 25 times the typical size: so improbable that it never happens in
# practice. Manufacturing variation, by contrast, changes transistor currents by factors of $e$ *routinely*
# (Module 2). That is why this problem set, and our papers, ignore noise and focus on variation.
#
# Noise becomes important only for circuits whose nodes approach $C_T$, which is an active research area in its own
# right ("computing near $k_B T$").
#
# **If you want to learn more** (optional):
#
# * *The Feynman Lectures on Physics*, Vol. I, Ch. 41 ("The Brownian Movement"): equipartition and thermal noise in
#   circuits, at the level of first-year physics. Free online.
# * R. Sarpeshkar, *Ultra Low Power Bioelectronics* (Cambridge, 2010), the chapters on noise: a physical, intuitive
#   treatment of noise in subthreshold transistors specifically.
# * B. Razavi, *Design of Analog CMOS Integrated Circuits*, the noise chapter: the standard engineering treatment,
#   including "$kT/C$ noise".
# * For research on circuits that *do* compute near $k_BT$: N. Freitas, J.-C. Delvenne and M. Esposito,
#   *Phys. Rev. X* **11**, 031064 (2021); and, from our group, N. Freitas *et al.*, "Taming nonequilibrium thermal
#   fluctuations in subthreshold CMOS circuits", *Phys. Rev. Appl.* **25**, 034061 (2026) ([SD] ref. 32).
# * In our papers: the [RU] main-text paragraph after Eq. 10, which makes this argument in two sentences.

# %% [markdown]
# ## 0.5 Road map
#
# Here is where we're going. Each module ends with pointers into the papers, and the notation matches them exactly,
# so by the end you should be able to read the supplementary material of both papers directly.
#
# | # | Module | What you derive | Checked against |
# |---|---|---|---|
# | 1 | The subthreshold transistor | the I–V curves $I = I_n e^{U_g-U_s}(1-e^{U_s-U_d})$ and what follows: saturation within a few $V_T$, 60 mV/decade, on/off ratio $e^{U_{dd}}$ | the I–V curves in code |
# | 2 | Variation | log-normal currents; why variation makes gates both leakier and slower on average | Monte Carlo |
# | 3 | The inverter | its ODE, its transfer curve, gain $-(e^{U_{dd}/2}-1)$, restoration | `project_ekv` |
# | 4 | Regeneration | the imbalance at which an inverter stops restoring, and the probability $P_g$ that it does | Monte Carlo over random inverters |
# | 5 | Delay | the switching waveform, delay $\propto C V_{dd} / I_{on}$, delay distributions and chains | Monte Carlo over random chains |
# | 6 | Energy | charging vs. leakage, and the optimal $V_{dd}$ | `project_ekv` energy measurements |
# | 7 | Wires | the distributed RC line, when a wire's resistance matters, and the open questions for interconnect | an RC-ladder simulation |
#
# The destination is a toy version of the main result of [RU]. That paper finds the minimum energy per
# operation of a circuit allowed an error rate $p$, with variation strength $\sigma$:
#
# $$ \frac{E^*}{E_{ref}} \approx 2\left(\frac{V_0 + V_\Delta}{V_{ref}}\right)^2, \qquad
#    e^{V_0/V_T} \propto \frac{\ell}{\rho}, \qquad
#    \frac{V_\Delta}{V_T} = \sigma^2 + \ln(1+\xi). $$
#
# Here $\ell$ is the circuit depth (gates on the longest path), $\rho$ the fraction of gates that switch per operation,
# and $\xi$ how far the clock period must exceed the average delay to keep the error rate at $p$. In Module 6 you will
# derive a toy version of this for a chain of inverters: the $\ell/\rho$, the $\sigma^2$ and the $\ln(1+\xi)$ will each
# appear, and you'll know where each comes from.
#
# ## Summary
#
# * Switching a capacitor costs $C V_{dd}^2$ per cycle, independent of the resistor, transistor or other conductor in the way. Lowering $V_{dd}$ from 1 V to ~0.12 V
#   is worth a factor of ~70.
# * Thermal noise is negligible at these voltages because real nodes are hundreds of times larger than $C_T \approx 6$ aF.
# * Two things stop us: leakage, whose share of the energy grows exponentially as $V_{dd}$ drops, and manufacturing
#   variation (leading to errors).
#   The rest of the problem set turns both into formulas.
#
# **Reading now:** [RU] main text pp. 1–4 (through Eq. 10); [SD] introduction and Fig. 1.
