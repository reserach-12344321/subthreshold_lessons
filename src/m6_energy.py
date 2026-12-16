# %% [markdown]
# # Module 6 — Energy and the optimal supply voltage
#
# **Goals.** By the end of this module you should be able to
#
# 1. split the energy a gate draws from its supply into a **charging** part ($\propto C V_{dd}^2$) and a **leakage** part
#    ($\propto V_{dd}\, I_{leak}\, \times$ time), and measure both in simulation;
# 2. build a toy model of a clocked logic block in which the clock period is set by an allowed error rate $p$, and find
#    the supply voltage $V^*$ that minimizes energy;
# 3. recognize, in your toy model, the structure of the papers' main result ([RU] Eqs. 4–9);
#
# **You need** Module 3 (the inverter ODE), Module 2 (log-normal strengths, $\Phi$), and Module 5 (delays: a step-driven
# inverter switches in $\tau_d=\ln(\sqrt d+1)/\alpha$; delays are log-normal; the CLT clock margin $\xi$).
#
# > **In the papers.** This module is a toy version of [RU] main text Eqs. 4–9 and SM Sec. F (F.1: the energy of a NOT
# > gate, Eqs. F1–F7; F.3: the energy–reliability optimization).

# %%
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent))   # makes pset_tools importable
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.special import lambertw
from scipy.optimize import minimize_scalar
import project_ekv as ekv
from project_ekv import Parameter as P
import pset_tools as pt
plt.style.use("default")   # white backgrounds, even in dark-themed editors like PyCharm
pt.setup_plots()          # a few readability tweaks on top

# %% [markdown]
# ## 6.1 Where the energy goes
#
# Every joule a CMOS circuit uses comes out of the supply: $E(t) = \int_0^t V_{dd}\, I_{dd}(t')\,dt'$, where $I_{dd}$ is the
# current leaving the supply. In the inverter the only path out of the supply is the PMOS, so $I_{dd} = I_p$.
#
# Consider the **charging transition**: the input steps from high to low at $t=0$, the output charges from 0 to (almost)
# $V_{dd}$, and then the gate sits there with its NMOS off.
#
# **Problem 6.1 [pen].**
#
# (a) The supply has to deliver the charge $Q = C V_{dd}$ that ends up on the output capacitor, and it delivers it at
# voltage $V_{dd}$. What energy does that cost? How much of it is stored on the capacitor at the end, and where does the
# rest go? (Notice the answer doesn't depend on how strong the PMOS is.)
#
# (b) After the transition the NMOS is "off" ($V_{gs}=0$, so $x=1$) but not *off*: using Module 1, what current does it
# leak from the output to ground, and hence out of the supply? What energy does this cost over a time $t$?
#
# (c) Put (a) and (b) together, in units of $C V_T^2$ and with time in `project_ekv` units ($C_0 V_T/I_0$, and $C=C_0$):
#
# $$ \frac{E(t)}{C V_T^2} \approx U_{dd}^2 + U_{dd}\,\alpha_n\,\frac{t I_0}{C V_T}. \tag{6.1}$$
#
# Compare with [RU] Eq. F6 (with $x=1$). What does the analogous formula look like for a **discharging** transition (input
# steps low to high)? Compare with [RU] Eq. F7.

# %% [markdown]
# ### BEGIN SOLUTION
# (a) $E = Q V_{dd} = C V_{dd}^2$. The capacitor ends up storing $\tfrac12 C V_{dd}^2$; the other half is dissipated as heat
# in the PMOS channel while it conducts (it's the same $\tfrac12$ you get charging a capacitor through any resistor; the
# transistor's I–V curve doesn't matter because the total charge and the supply voltage are fixed).
#
# (b) The NMOS with $U_g = U_s = 0$ and $U_d = U_{out}\approx U_{dd}$ conducts $I_n(1-e^{-U_{out}}) \approx I_n$. That
# current is replaced by the supply through the PMOS, so the energy is $V_{dd} I_n t$.
#
# (c) Dividing by $C V_T^2$: $U_{dd}^2 + U_{dd}\,(I_n/I_0)\,(t I_0/(C V_T))$. [RU] F6 has the same two terms (its second
# term carries the general $x$ and is written in units of the switching time $CV_T/(I_0e^{U_{dd}})$).
# For a discharging transition the supply delivers no charging energy at all (the capacitor dumps its stored
# $\tfrac12CV_{dd}^2$ into the NMOS); it only feeds the leakage of the now-off PMOS, $E/(CV_T^2) \approx U_{dd}\,\alpha_p\,tI_0/(CV_T)$,
# which is [RU] F7 with $x=d$. Over a full 0→1→0 cycle the supply therefore pays $CV_{dd}^2$ once.
# ### END SOLUTION

# %% [markdown]
# **Problem 6.2 [code].** Implement Eq. 6.1 and its discharging analogue, then compare with the energy the simulator
# measures flowing out of the supply (`ekv.EnergySaveGroup`; see Sec. 6 of `project_ekv/examples/tutorial.ipynb`).
# The formulas describe the energy once the switching is over: a straight line in $t$. The check fits a line to the
# simulated energy after 20 switching times and compares its intercept (the one-off cost of the transition) and its
# slope (the leakage power) with yours.

# %%
def E_charging(t, Udd, alpha_n, alpha_p):
    """Eq. 6.1: energy from the supply (units C V_T^2) after a charging transition at t = 0. C = I_0 = V_T = 1."""
    ### BEGIN SOLUTION
    return Udd**2 + Udd * alpha_n * t
    ### END SOLUTION


def E_discharging(t, Udd, alpha_n, alpha_p):
    """Energy from the supply after a discharging transition at t = 0."""
    ### BEGIN SOLUTION
    return Udd * alpha_p * t
    ### END SOLUTION


def supply_energy(Udd, alpha_n, alpha_p, rising_output, ts):
    """Simulate one inverter (C = 1) whose input steps at t = 0; return the supply energy at times ts."""
    vdd, gnd, inp, out = (ekv.Node(s) for s in ("vdd", "gnd", "in", "out"))
    inv = pt.Inverter(inp, out, vdd, gnd, alpha_n, alpha_p, 1.0)
    s_vdd, s_gnd, s_in = (ekv.VoltageSource([n]) for n in (vdd, gnd, inp))
    cc = ekv.CompiledCircuit([inv, s_vdd, s_gnd, s_in])
    srcs = {s_vdd: P(Udd), s_gnd: P(0.0), s_in: P(0.0 if rising_output else Udd)}
    q0 = ekv.voltages_to_charges(cc, srcs, {out: P(0.0 if rising_output else Udd)})
    energy = ekv.EnergySaveGroup(ts, [s_vdd])
    res = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, ts[-1]], srcs), [energy],
                       ekv.SolverSpec(rtol=1e-10, atol=1e-13))
    return res[energy][:, 0]


Udd, an, ap = 4.0, 1.5, 0.7
tick = 1 / np.exp(Udd)                      # the switching time C V_T / (I_0 e^{U_dd})
ts = np.linspace(0, 150 * tick, 600)
late = ts > 20 * tick
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, rising, model in [(axs[0], True, E_charging), (axs[1], False, E_discharging)]:
    E_sim = supply_energy(Udd, an, ap, rising, ts)
    ax.plot(ts / tick, E_sim, lw=3, alpha=0.5, label="project_ekv")
    ax.plot(ts / tick, model(ts, Udd, an, ap), "k--", label="model")
    ax.set_title("charging transition" if rising else "discharging transition")
    ax.set_xlabel(r"$t$ [switching times $CV_T/I_0e^{U_{dd}}$]"); ax.set_ylabel(r"$E$ [$CV_T^2$]"); ax.legend()
    slope, intercept = np.polyfit(ts[late], E_sim[late], 1)
    name = "charging" if rising else "discharging"
    pt.check(f"{name}: one-off transition energy", model(0.0, Udd, an, ap), intercept, rtol=3e-2, atol=0.3)
    pt.check(f"{name}: leakage power", model(1.0, Udd, an, ap) - model(0.0, Udd, an, ap), slope, rtol=3e-2)
plt.tight_layout(); plt.show()
print(f"charging part ~ U_dd^2 = {Udd**2:.0f} C V_T^2; leakage per switching time ~ U_dd * alpha_n * tick = {Udd * an * tick:.3f}")

# %% [markdown]
# The leakage per switching time is tiny, $U_{dd}\alpha_n e^{-U_{dd}}$ against $U_{dd}^2$. But a real gate does not switch
# every switching time: it switches at most once per **clock period**, and the clock period has to be long enough for the
# *slowest* path through a whole block of logic. During all of that time, every gate leaks. That is the tradeoff.
#
# ## 6.2 How long is a gate delay inside a chain?
#
# Module 5 gave the delay of an inverter whose input is an ideal step, $\tau_d = \ln(\sqrt d + 1)/\alpha \approx U_{dd}/(2\alpha)$,
# i.e. $t_0 = C V_{dd}/(2 I_0 e^{U_{dd}})$ for a nominal gate. Inside a chain, each gate is driven by the *previous gate's
# output*, which is not a step.
#
# **Problem 6.3 [code + pen].** Write `chain_stage_delays(Udd, ell)`: simulate a chain of `ell` nominal inverters
# ($C = I_0 = 1$) whose input steps from 0 to $U_{dd}$ at $t=0$, find the time at which each node crosses $V_{dd}/2$,
# and return the delay of each stage (an array of length `ell`, in simulator time units): the time from its input's
# crossing to its output's crossing, counting the first stage from the step. `pt.InverterChain`,
# `chain.settled_charges`, `chain.sources` and `pt.crossing_time` do most of the work.
#
# The cell runs it for 10 stages at $U_{dd}=5$, prints each stage's delay in units of $t_0$, and computes $\kappa$, the
# ratio of the total chain delay to $10\,t_0$. Then explain, roughly, why a stage driven by another stage is about
# twice as slow as a stage driven by a step. (Hint: how big is the PMOS current when its gate is only halfway down?)

# %%
Udd, ell = 5.0, 10
d = np.exp(Udd)
t0 = Udd / (2 * d)                        # step-driven delay of one nominal inverter, C = I_0 = 1



def chain_stage_delays(Udd, ell):
    """Delay of each stage of a nominal ell-inverter chain after a 0 -> Udd input step at t = 0 (simulator units)."""
    ### BEGIN SOLUTION
    chain = pt.InverterChain(ell, 1.0, 1.0, 1.0)
    q = chain.settled_charges(Udd, 0.0)
    ts = np.linspace(0, 6 * ell * Udd / (2 * np.exp(Udd)), 6000)
    save = ekv.VoltageSaveGroup(ts, chain.outputs)
    res = ekv.simulate(chain.compiled, q, ekv.InputSchedule([0, ts[-1]], chain.sources(Udd, Udd)), [save],
                       ekv.SolverSpec())
    crossings = np.array([pt.crossing_time(ts, res[save][:, k], Udd / 2, rising=(k % 2 == 1)) for k in range(ell)])
    return np.diff(np.concatenate([[0.0], crossings]))
    ### END SOLUTION


stage_delays = chain_stage_delays(Udd, ell)
kappa = stage_delays.sum() / (ell * t0)
print("stage delays / t0:", np.round(stage_delays / t0, 2))
print(f"kappa = {kappa:.3f}")

# %% [markdown]
# ### BEGIN SOLUTION
# The first stage (step-driven) takes $\approx 1\,t_0$; every later stage takes $\approx 2\,t_0$, so $\kappa\approx 1.9$ for 10
# stages and $\to 2$ for long chains. Heuristic: the driving current is exponential in the gate voltage, so while a stage's
# input is still near mid-swing its pull-up/pull-down current is only $\sim e^{U_{dd}/2}$ instead of $e^{U_{dd}}$, and almost
# nothing happens. The output only gets going once the input is close to its rail. The input takes about one $t_0$ to go
# from mid-swing to near the rail (the logistic of Module 5 is symmetric about its midpoint), then the output needs its own
# $t_0$ to reach mid-swing: midpoint to midpoint is $\approx 2t_0 = CV_{dd}/(I_0e^{U_{dd}})$. [RU] SM C–D treat the real
# gate-to-gate problem for NANDs.
# ### END SOLUTION

# %% [markdown]
# ## 6.3 A toy model of a clocked logic block
#
# Now the energy–reliability tradeoff. Model one pipeline stage as follows.
#
# * Its critical path is a chain of $\ell$ gates. Each gate has load $C$. Each transistor's strength is random,
#   $\ln\alpha_{n/p}\sim\mathcal N(0,\sigma^2)$ independently (here $\sigma$ is **per transistor**).
# * Per clock cycle, a fraction $\rho$ of the gates make a 0→1 transition (the **activity**).
# * Every gate leaks through its off transistor for the whole clock period $S$.
# * The gate delay is $t_d = \kappa\, C V_{dd}/(2\alpha I_0 e^{U_{dd}})$, and the path delay is the sum of $\ell$ of them.
#   The clock is set so that the path is late with probability $p$: by the CLT (Module 5),
#   $S = \langle T_{path}\rangle (1+\xi)$ with $\xi = (z/\sqrt\ell)\sqrt{e^{\sigma^2}-1}$, $z = \Phi^{-1}(1-p)$.
#
# **Problem 6.4 [pen].** Show that the energy per cycle, per gate, is
#
# $$ \frac{E}{\ell\, C V_{dd}^2} = \rho + A\, e^{-U_{dd}}, \qquad A = \frac{\kappa\,\ell\,(1+\xi)}{2}\, e^{\sigma^2}. \tag{6.2}$$
#
# Where does the $e^{\sigma^2}$ come from? Explain it in one sentence each for the two halves $e^{\sigma^2/2}\cdot e^{\sigma^2/2}$.
# Then put Eq. 6.2 next to [RU] Eqs. 8–9 and identify their clock period in units of mean gate delays, $\mathcal T$, in
# your model.

# %% [markdown]
# ### BEGIN SOLUTION
# Charging: $\rho\,\ell\,C V_{dd}^2$. Leakage: $\ell$ gates $\times\,V_{dd}\langle I_{leak}\rangle S$ with $\langle I_{leak}\rangle = I_0\langle\alpha\rangle = I_0e^{\sigma^2/2}$.
# Clock: $S = \ell\langle t_d\rangle(1+\xi)$ with $\langle t_d\rangle = \kappa C V_{dd}/(2I_0e^{U_{dd}})\cdot\langle 1/\alpha\rangle$ and
# $\langle1/\alpha\rangle = e^{\sigma^2/2}$. Then
# $$ \frac{E}{\ell CV_{dd}^2} = \rho + \frac{V_{dd} I_0 e^{\sigma^2/2}}{C V_{dd}^2}\cdot \ell(1+\xi)\frac{\kappa C V_{dd}}{2 I_0 e^{U_{dd}}}e^{\sigma^2/2}
#   = \rho + \frac{\kappa\ell(1+\xi)}{2}e^{\sigma^2}e^{-U_{dd}}. $$
# One $e^{\sigma^2/2}$: variation makes transistors **leakier on average** (the mean of a log-normal exceeds its median).
# The other: variation makes gates **slower on average**, so the clock must be longer, and there is more time to leak.
# Dividing by $\rho$ gives $1 + \rho^{-1}e^{-U_{dd}}e^{\sigma^2}\,\mathcal T$ with $\mathcal T = \kappa\ell(1+\xi)/2$ — the clock period
# measured in mean gate delays (up to the constant convention for "a gate delay"), exactly the structure of [RU] Eq. 8.
# ### END SOLUTION

# %%
def xi_clt(p, ell, sigma):
    """CLT clock margin: S = <T_path> (1 + xi) gives miss probability p."""
    ### BEGIN SOLUTION
    return norm.isf(p) / np.sqrt(ell) * np.sqrt(np.exp(sigma**2) - 1)
    ### END SOLUTION


def clock_period(Udd, ell, sigma, p, kappa, C=1.0):
    """S in project_ekv units (C_0 V_T / I_0), with I_0 = 1."""
    ### BEGIN SOLUTION
    t_d_mean = kappa * C * Udd / (2 * np.exp(Udd)) * np.exp(sigma**2 / 2)
    return ell * t_d_mean * (1 + xi_clt(p, ell, sigma))
    ### END SOLUTION


def energy_per_cycle(Udd, ell, rho, sigma, p, kappa, C=1.0):
    """Eq. 6.2 times ell C V_dd^2: energy per clock cycle of the whole chain, units C_0 V_T^2."""
    ### BEGIN SOLUTION
    A = kappa * ell * (1 + xi_clt(p, ell, sigma)) / 2 * np.exp(sigma**2)
    return ell * C * Udd**2 * (rho + A * np.exp(-Udd))
    ### END SOLUTION

# %% [markdown]
# **Problem 6.5 [code].** Test the toy model against the simulator. A chain of $\ell=10$ inverters whose input toggles every
# clock period has activity $\rho=\tfrac12$ (every gate switches every cycle; half of those are 0→1). Simulate 4000 random
# chains with $\sigma=0.5$ at $U_{dd}=5$, clocked at $S$ = `clock_period(..., p=0.01, kappa=kappa)`, and record
#
# * the mean energy per cycle drawn from the supply (`ekv.SegmentEnergySaveGroup`), and
# * the fraction of cycles in which the chain's output is on the wrong side of $V_{dd}/2$ at the clock edge.
#
# The scaffold is written for you; read it, then run it.

# %%
Udd, ell, sigma, p = 5.0, 10, 0.5, 1e-2
S = clock_period(Udd, ell, sigma, p, kappa)
N, K = 4000, 8                                            # chains, clock cycles
rng = np.random.default_rng(1)
chains = pt.InverterChain(ell, np.exp(sigma * rng.standard_normal((N, ell))),
                          np.exp(sigma * rng.standard_normal((N, ell))), 1.0)
q0 = chains.settled_charges(Udd, 0.0)
times = np.arange(K + 1) * S
levels = np.array([Udd, 0.0] * (K // 2))                  # the input toggles every cycle
sources = {chains.src_vdd: P(Udd), chains.src_gnd: P(0.0), chains.src_in: P(levels, (K,))}
per_cycle = ekv.SegmentEnergySaveGroup([chains.src_vdd])
at_edge = ekv.VoltageSaveGroup(times[1:] - 1e-9 * S, [chains.outputs[-1]])   # just before each clock edge
res = ekv.simulate(chains.compiled, q0, ekv.InputSchedule(times, sources), [per_cycle, at_edge],
                   ekv.SolverSpec(rtol=1e-7, atol=1e-10))

E_sim = res[per_cycle][:, 1:, 0].mean()                   # skip the first cycle
wrong = (res[at_edge][..., 0] > Udd / 2) != (levels > Udd / 2)   # ell is even: output should follow input
print(f"S = {S:.3f}; energy per cycle: simulated {E_sim:.1f}, toy model {energy_per_cycle(Udd, ell, 0.5, sigma, p, kappa):.1f}"
      f"  (charging part {ell * 0.5 * Udd**2:.1f})")
print(f"timing-miss rate: simulated {wrong[:, 1:].mean():.4f}, target p = {p}")
pt.check("toy-model energy per cycle", energy_per_cycle(Udd, ell, 0.5, sigma, p, kappa), E_sim, rtol=5e-2)

# %% [markdown]
# **Problem 6.6 [pen].** The energy agrees well, but the simulated miss rate is about twice the target. Which assumption of
# the clock model is responsible? (Hint: the sum of 10 log-normals is not quite Gaussian. Which way is it skewed?)
# How does [RU] main-text Eq. 7 fix this? Look for the term with $\eta$, and see [RU] SM D–E.

# %% [markdown]
# ### BEGIN SOLUTION
# The CLT treats the path delay as Gaussian, but a sum of a few log-normals is right-skewed: its upper tail is heavier
# than a Gaussian with the same mean and variance, so the $1-p$ quantile sits further out than $\langle T\rangle(1+\xi)$ and
# more paths miss than predicted. [RU] Eq. 7's factor $(1 + \eta z/\sqrt\ell)$ is a skewness correction to the quantile (it
# comes from matching higher cumulants, SM D.1, and from an analytical tail law, SM E). It vanishes as $\ell\to\infty$,
# as the CLT says it should. (The paper's $z$ also uses $p/\pi_\ell$, the probability that the longest path is exercised.)
# ### END SOLUTION

# %% [markdown]
# ## 6.4 The optimal supply voltage
#
# Eq. 6.2 times $V_{dd}^2$ is a competition: the charging term grows like $U_{dd}^2$, the leakage term like
# $U_{dd}^2 e^{-U_{dd}}$, which *falls*. Per gate and in units of $C V_T^2$,
#
# $$ e(U) = U^2\left(\rho + A e^{-U}\right). $$
#
# **Problem 6.7 [pen].** (a) Show that the minimum satisfies $A e^{-U^*}(U^*-2) = 2\rho$, and solve it exactly with the
# Lambert W function ($W(z)e^{W(z)} = z$; you need the $W_{-1}$ branch).
# (b) Show that, iterating once,
#
# $$ U^* \approx \underbrace{\ln\frac{\kappa\ell}{\rho}}_{\text{geometry}} \;+\; \underbrace{\sigma^2 + \ln(1+\xi)}_{\text{variation and reliability}} \;+\; \ln\frac{U^*-2}{4}, $$
#
# and match the first two groups to $V_0$ and $V_\Delta$ of [RU] Eqs. 5–6.
# (c) Show that $E^*/E_{ref} = (V^*/V_{ref})^2\, U^*/(U^*-2)$, where $E_{ref} = \rho\, C V_{ref}^2$ is the energy per gate per cycle of a
# reference circuit at $V_{ref}=1$ V (where leakage is negligible). Compare with the form of [RU] Eq. 4.

# %% [markdown]
# ### BEGIN SOLUTION
# (a) $e'(U) = 2U(\rho + Ae^{-U}) - U^2 A e^{-U} = 0 \Rightarrow 2\rho = Ae^{-U}(U-2)$. With $w = U-2$:
# $-w e^{-w} = -2\rho e^2/A$, so $-w = W(-2\rho e^2/A)$ and, taking the branch with $w>1$ (the minimum, not the maximum),
# $U^* = 2 - W_{-1}(-2\rho e^2/A)$. A minimum exists only if $2\rho e^2/A < 1/e$.
#
# (b) Taking logs: $U^* = \ln(A/2\rho) + \ln(U^*-2) = \ln\frac{\kappa\ell}{\rho} + \sigma^2 + \ln(1+\xi) + \ln\frac{U^*-2}{4}$.
# [RU] Eq. 5: $e^{V_0/V_T}\propto \ell/\rho$, i.e. $V_0/V_T = \ln(\ell/\rho) + $ const; Eq. 6: $V_\Delta/V_T = \sigma^2+\ln(1+\xi)$, the same as here.
#
# (c) At the optimum $Ae^{-U^*} = 2\rho/(U^*-2)$, so $e^* = \rho\,U^{*2}\,U^*/(U^*-2)$ and dividing by $\rho\,U_{ref}^2$ gives the result.
# [RU] Eq. 4 has the same form, $E^*/E_{ref}\approx 2((V_0+V_\Delta)/V_{ref})^2$: quadratic in the optimal voltage with an O(1)
# prefactor. Ours is $U^*/(U^*-2)\approx 1.4$–$1.6$ in the relevant range rather than 2, and our $V^*$ carries the extra
# $\ln((U^*-2)/4)$ and $\ln\kappa$; the toy model is not calibrated to the paper's circuits.
# ### END SOLUTION

# %%
def U_star(ell, rho, sigma, p, kappa):
    """Exact minimizer of e(U), via Lambert W."""
    ### BEGIN SOLUTION
    A = kappa * ell * (1 + xi_clt(p, ell, sigma)) / 2 * np.exp(sigma**2)
    return 2 - np.real(lambertw(-2 * rho * np.exp(2) / A, -1))
    ### END SOLUTION


def U_star_approx(ell, rho, sigma, p, kappa, iterations=1):
    """The expansion of Problem 6.7(b), starting from the leading term and iterating."""
    ### BEGIN SOLUTION
    lead = np.log(kappa * ell / rho) + sigma**2 + np.log(1 + xi_clt(p, ell, sigma))
    U = lead
    for _ in range(iterations):
        U = lead + np.log((U - 2) / 4)
    return U
    ### END SOLUTION


params = dict(ell=20, rho=0.1, sigma=0.5, p=1e-3, kappa=kappa)
U_num = minimize_scalar(lambda U: energy_per_cycle(U, params["ell"], params["rho"], params["sigma"], params["p"], kappa),
                        bounds=(2.5, 30), method="bounded", options={"xatol": 1e-10}).x
pt.check("Lambert-W optimum vs numerical minimization", U_star(**params), U_num, rtol=1e-6)
VT_mV = 1e3 * pt.thermal_voltage(300)
for it in [0, 1, 3]:
    print(f"approximation, {it} iteration(s): U* = {U_star_approx(**params, iterations=it):.3f}")
Us = U_star(**params)
print(f"exact: U* = {Us:.3f}  ->  V* = {Us * VT_mV:.0f} mV;  E*/E_ref = {(Us * VT_mV / 1e3)**2 * Us / (Us - 2):.4f}")

# %% [markdown]
# **Problem 6.8 [code + pen].** Plot $E/E_{ref}$ per gate per cycle against $V_{dd}$ (in mV) for $\sigma = 0.5$ and
# $p \in \{10^{-1}, 10^{-3}, 10^{-6}, 10^{-9}\}$, and, in a second panel, for $p=10^{-3}$ and $\sigma\in\{0.25, 0.5, 1\}$.
# Mark each minimum. Do it by writing `plot_energy_vs_vdd(ax, sigma, p, label)`, which draws one curve on the axes
# `ax` and marks its minimum with a dot of the same color; the cell makes the two panels. Then answer: going from
# $p=10^{-1}$ to $p=10^{-9}$, how many $V_T$ does $V^*$ move, and how much energy does that cost? Which matters more, reliability or variation? Compare with [RU] Fig. 2(b), keeping in mind what
# the toy model leaves out: path statistics ($\pi_\ell$), the skew correction ($\eta$), NAND-specific delays, and the
# static-failure floor $V_{stat}$ of [RU] Fig. 2(c), below which Module 4's regeneration failures eat the whole error budget.

# %%
ell, rho = 20, 0.1
E_ref = rho * (1e3 / VT_mV) ** 2                     # per gate per cycle, in C V_T^2 (V_ref = 1 V)


def plot_energy_vs_vdd(ax, sigma, p, label):
    """On `ax`, plot E/E_ref per gate per cycle against V_dd from 80 to 320 mV (toy model, ell = 20, rho = 0.1,
    the kappa you measured), with legend label `label`, and mark the minimum U_star with a dot of the same color."""
    ### BEGIN SOLUTION
    V_mV = np.linspace(80, 320, 400)
    e = energy_per_cycle(V_mV / VT_mV, ell, rho, sigma, p, kappa) / ell / E_ref
    line, = ax.semilogy(V_mV, e, label=label)
    Us = U_star(ell, rho, sigma, p, kappa)
    ax.plot(Us * VT_mV, energy_per_cycle(Us, ell, rho, sigma, p, kappa) / ell / E_ref, "o", color=line.get_color())
    ### END SOLUTION


fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for p_ in [1e-1, 1e-3, 1e-6, 1e-9]:
    plot_energy_vs_vdd(axs[0], 0.5, p_, f"$p=10^{{{int(np.log10(p_))}}}$")
for s_ in [0.25, 0.5, 1.0]:
    plot_energy_vs_vdd(axs[1], s_, 1e-3, fr"$\sigma={s_}$")
axs[0].set_title(r"$\sigma = 0.5$"); axs[1].set_title(r"$p = 10^{-3}$")
for ax in axs:
    ax.set_xlabel(r"$V_{dd}$ [mV]"); ax.legend()
axs[0].set_ylabel(r"$E/E_{ref}$ (per gate per cycle; $V_{ref}=1$ V)")
plt.tight_layout(); plt.show()

for p_ in [1e-1, 1e-9]:
    Us = U_star(ell, rho, 0.5, p_, kappa)
    print(f"p = {p_:.0e}: V* = {Us * VT_mV:.0f} mV, E*/E_ref = {(Us * VT_mV / 1e3)**2 * Us / (Us - 2):.4f}")

# %% [markdown]
# ### BEGIN SOLUTION
# $V^*$ depends on $p$ only through $\ln(1+\xi)$, and $\xi$ grows only like $\Phi^{-1}(1-p)$, roughly $\sqrt{2\ln(1/p)}$.
# Eight decades of $p$ move $V^*$ by about half a $V_T$ here (167 → 180 mV) and raise $E^*$ by ~13%, not by orders of magnitude.
# Variation enters as $\sigma^2$ directly in $V^*$, so going from $\sigma=0.5$ to $1$ costs more than going from $p=10^{-1}$ to $10^{-9}$.
# Both trends, and $E^*/E_{ref}$ of a few percent (a $\sim 20\times$ saving), are qualitatively those of [RU] Fig. 2(b);
# the numbers should not be compared closely. In the toy model, nothing stops $p\to 0$; in reality static failure sets a
# floor (Module 4), and at tiny $p$ the rare-event physics the paper warns about takes over.
# ### END SOLUTION

# %% [markdown]
# ## Summary
#
# * Energy = charging ($\approx CV_{dd}^2$ per 0→1 transition) + leakage ($V_{dd}I_{leak}$ for the whole clock period).
# * Within a chain a gate takes $\approx C V_{dd}/(I_0 e^{U_{dd}})$, about twice its step-driven delay.
# * Setting the clock from an error budget makes $E \propto V_{dd}^2(\rho + A e^{-U_{dd}})$ with $A \propto \ell(1+\xi)e^{\sigma^2}$.
#   The optimum is $V^*/V_T \approx \ln(\ell/\rho) + \sigma^2 + \ln(1+\xi) + \dots$, the structure of [RU] Eqs. 4–6. Reliability
#   is cheap ($\ln(1+\xi)$), variation is expensive ($\sigma^2$).
#
# **Reading now:** [RU] main text (all of it) and SM F; [RU] SM D–E for the delay tails.
#
# Module 7 takes all of this to interconnect.
