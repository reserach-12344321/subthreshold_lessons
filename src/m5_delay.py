# %% [markdown]
# # Module 5 — Delay: how long does an inverter take to switch, and how long *might* it take?
#
# **Goals.** By the end of this module you should be able to
#
# 1. solve the inverter's switching dynamics approximately, by splitting them into an *inner* and an *outer* regime;
# 2. derive the inverter's delay, and recognize it as the classic "$CV/I$" in disguise;
# 3. turn random transistor strengths into a random delay, and compute the clock period needed for a target error rate;
# 4. explain why a chain of inverters is slower than the sum of its stages' step-response delays, and what the
#    central limit theorem does (and does not) tell you about the delay of a long path.
#
# **You need** Module 2 (log-normal strengths, $\Phi$, $\Phi^{-1}$), Module 3 (Eq. 3.1, the inverter ODE) and Module 4
# (expanding in a small parameter, Problems 4.3–4.4).
#
# > **In the papers.** This module unpacks [RU] SM Sec. C.1 (inverter switching, Eqs. C4–C17) and prepares you for
# > [RU] SM Sec. D (delays through chains of gates, Eqs. D3, D9–D11), and the clock-margin formula [RU] main-text Eq. 7.
# > The paper's real target is the NAND gate ([RU] SM C.2–C.3); the inverter is the same physics with one degree of freedom.

# %%
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent))   # makes pset_tools importable
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import project_ekv as ekv
from project_ekv import Parameter as P
import pset_tools as pt
plt.style.use("default")   # white backgrounds, even in dark-themed editors like PyCharm
pt.setup_plots()          # a few readability tweaks on top

# %% [markdown]
# Two measurement routines we'll use throughout. They run `project_ekv` and return delays in the dimensionless time
# $\tau$ of Module 3 (in simulator units $V_T=C=I_0=1$, so $\tau = t\,d$). The **delay** of a gate is the time from its
# input switching to its output crossing $V_{dd}/2$. You don't need to modify these.

# %%
def measure_step_delay(Udd, alpha_n, alpha_p, rising=True, tau_max=300.0, n_times=3000):
    """Delay (in tau) of a single inverter whose input steps at tau = 0.

    rising=True: input steps high -> low, the output charges 0 -> V_dd through the PMOS.
    rising=False: input steps low -> high, the output discharges V_dd -> 0 through the NMOS.
    alpha_n, alpha_p broadcast (arrays give a Monte Carlo batch). Log-spaced save times give
    the same relative resolution for fast and slow samples.
    """
    d = np.exp(Udd)
    vdd, gnd, inp, out = (ekv.Node(s) for s in ("vdd", "gnd", "in", "out"))
    inv = pt.Inverter(inp, out, vdd, gnd, alpha_n, alpha_p, 1.0)
    s_vdd, s_gnd, s_in = (ekv.VoltageSource([n]) for n in (vdd, gnd, inp))
    cc = ekv.CompiledCircuit([inv, s_vdd, s_gnd, s_in])
    srcs = {s_vdd: P(float(Udd)), s_gnd: P(0.0), s_in: P(0.0 if rising else float(Udd))}
    q0 = ekv.voltages_to_charges(cc, srcs, {out: P(0.0 if rising else float(Udd))})
    ts = np.geomspace(1e-3, tau_max, n_times) / d
    save = ekv.VoltageSaveGroup(ts, [out])
    res = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, ts[-1]], srcs), [save], ekv.SolverSpec(rtol=1e-9, atol=1e-12))
    return pt.crossing_time(ts, np.asarray(res[save])[..., 0], Udd / 2, rising=rising) * d


def measure_chain_delay(Udd, alpha_n, alpha_p, tau_max=200.0, n_times=4001):
    """Delay (in tau) of a chain of inverters, from the input stepping high -> low to the LAST node crossing V_dd/2.

    alpha_n, alpha_p have shape batch + (n_stages,). Returns the delay, shape batch.
    """
    an, ap = np.asarray(alpha_n, float), np.asarray(alpha_p, float)
    n_stages = an.shape[-1]
    chain = pt.InverterChain(n_stages, an, ap)
    q0 = chain.settled_charges(Udd, Udd)                       # settle with the input high...
    d = np.exp(Udd)
    ts = np.linspace(0.0, tau_max / d, n_times)
    save = ekv.VoltageSaveGroup(ts, [chain.outputs[-1]])
    res = ekv.simulate(chain.compiled, q0, ekv.InputSchedule([0.0, ts[-1]], chain.sources(Udd, 0.0)),  # ...then drop it
                       [save], ekv.SolverSpec(rtol=1e-8, atol=1e-11))
    last_rises = n_stages % 2 == 1
    return pt.crossing_time(ts, np.asarray(res[save])[..., 0], Udd / 2, rising=last_rises) * d

# %% [markdown]
# ## 5.1 The rising output: two regimes and a logistic
#
# Take Eq. 3.1 from Module 3,
#
# $$ \frac{dy}{d\tau} = \frac{\alpha_p}{x}\left(y-\frac{y^2}{d}\right) - \frac{\alpha_n x}{d}\,(y-1), $$
#
# and switch the input from high to low at $\tau=0$: from then on $x=1$, and the output starts at logic 0, $y(0)=1$.
# As the output charges, $y$ travels from $1$ to about $d$, a range of $e^{U_{dd}}$. Which terms matter depends on
# where $y$ is in that range:
#
# * **inner regime** ($y \ll d$, output still near ground): $y^2/d \ll y$, and the NMOS term is $\mathcal O(1/d)$,
#   so $dy/d\tau \approx \alpha_p y$. The output's *exponential* (i.e. $e^{U_{out}}$) grows exponentially:
#   $U_{out}$ rises **linearly** in time. The PMOS is fully on and its current barely depends on $V_{out}$ yet.
# * **outer regime** ($y \sim d$, output near $V_{dd}$): now $y^2/d$ matters. The PMOS current dies off as its
#   source–drain voltage collapses (Module 1: saturation is lost below a few $V_T$).
#
# ### Solving it systematically
#
# The bullets above are a guess about which terms matter where. Module 4 gave you a way to check such guesses: expand
# in the small parameter $\epsilon = 1/d = e^{-U_{dd}}$, after choosing the right **scaling** for each unknown (Problem
# 4.3). The new twist is that the right scaling of $y$ *changes during the switching event*: $y$ starts at 1 and ends
# near $d$. So we expand twice, once for each regime, and then stitch the two answers together. This is what [RU] SM
# C.1 does (Eqs. C7–C13).
#
# With $x = 1$ and $\epsilon = 1/d$, Eq. 3.1 reads
#
# $$ \frac{dy}{d\tau} = \alpha_p\left(y - \epsilon\,y^2\right) - \epsilon\,\alpha_n\,(y - 1), \qquad y(0) = 1. $$
#
# **Problem 5.1 [pen].**
#
# (a) *Inner regime ($y$ of order 1).* Substitute $y = y^{(0)} + \epsilon\,y^{(1)} + \dots$ and collect the $\epsilon^0$
# terms. Show that the leading-order equation is $dy^{(0)}/d\tau = \alpha_p\,y^{(0)}$ ([RU] Eq. C8), and solve it with
# $y^{(0)}(0) = 1$. What does $U_{out} = \ln y$ do?
#
# (b) *Where the inner solution breaks down.* The expansion treated $\epsilon y^2$ as small next to $y$. Their ratio is
# $\epsilon y$. Using your solution from (a), at roughly what time does $\epsilon y$ reach 1, and what is $U_{out}$
# then? Beyond that point the inner expansion is using the wrong scaling, like the naive expansion in Problem 4.3(d),
# and can't be trusted.
#
# (c) *Outer regime ($y$ of order $d$).* Rescale $y = d\,Y$, so that $Y = e^{U_{out} - U_{dd}}$ is of order 1 when the
# output is near $V_{dd}$. Substitute into the equation above and show
#
# $$ \frac{dY}{d\tau} = \alpha_p\left(Y - Y^2\right) - \epsilon\,\alpha_n\,(Y - \epsilon). $$
#
# Now expand $Y = Y^{(0)} + \epsilon\,Y^{(1)} + \dots$ and show that the leading order is
# $dY^{(0)}/d\tau = \alpha_p\left(Y^{(0)} - (Y^{(0)})^2\right)$ ([RU] Eq. C10). This is the **logistic equation** from your
# differential equations course, with growth rate $\alpha_p$ and carrying capacity 1. Notice that in both regimes the
# NMOS term drops out at leading order: the off NMOS only matters at order $\epsilon$.
#
# (d) *Stitching the regimes together.* For small $Y$, the logistic equation becomes $dY/d\tau = \alpha_p Y$, which is the
# inner equation again (multiply by $d$). The two regimes grow at the same rate, so a single solution can cover both:
# solve the logistic equation by separation of variables, starting from the inner initial condition $y(0) = 1$, i.e.
# $Y(0) = \epsilon$. Show that
#
# $$ \frac{y}{d} = \frac{e^{\alpha_p\tau}}{d-1+e^{\alpha_p\tau}}, \tag{5.1}$$
#
# and check that it reduces to your inner solution from (a) while $y \ll d$. This is [RU] Eq. C11 with $K_0 = 1$ and
# $r_0 = \alpha_p$.
#
# (e) *First correction: where the output stops.* Eq. 5.1 says the output climbs all the way to $V_{dd}$ ($Y\to1$).
# Collect the $\epsilon^1$ terms of the outer expansion to show
#
# $$ \frac{dY^{(1)}}{d\tau} = \alpha_p\left(1 - 2Y^{(0)}\right)Y^{(1)} - \alpha_n Y^{(0)} \qquad\text{([RU] Eq. C12)}. $$
#
# You don't need to solve this in full. At late times $Y^{(0)} \to 1$ and nothing changes any more, so
# $dY^{(1)}/d\tau \to 0$. Find the late-time $Y^{(1)}$, and show that the output settles at
# $Y \approx K_0 = 1 - \epsilon\,\alpha_n/\alpha_p$ ([RU] Eq. C13). What is the physical reason it stops short of $V_{dd}$?

# %% [markdown]
# ### BEGIN SOLUTION
# (a) The $\epsilon^0$ terms give $dy^{(0)}/d\tau = \alpha_p y^{(0)}$, so $y^{(0)} = e^{\alpha_p\tau}$ and $U_{out} = \alpha_p\tau$: the output
# voltage rises *linearly*, at $\alpha_p$ thermal voltages per unit of $\tau$.
#
# (b) $\epsilon y^{(0)} = e^{\alpha_p\tau}/d$ reaches 1 at $\alpha_p\tau \approx U_{dd}$, i.e. when $U_{out} \approx U_{dd}$. So the inner
# solution is good until the output is within a few $V_T$ of the top. In particular, at half swing ($y = \sqrt d$)
# $\epsilon y = 1/\sqrt d \ll 1$: the delay is decided in the inner regime, and is $\approx U_{dd}/(2\alpha_p)$.
#
# (c) With $y = dY$: $d\,\dot Y = \alpha_p(dY - d Y^2) - \epsilon\alpha_n(dY - 1)$. Divide by $d$:
# $\dot Y = \alpha_p(Y - Y^2) - \epsilon\alpha_n(Y - \epsilon)$. The $\epsilon^0$ terms are the logistic equation. (This assumes
# $\alpha_n/\alpha_p$ is of order 1. If the PMOS is so weak that $\alpha_p \lesssim \epsilon\alpha_n$, the "small" NMOS term isn't
# small; that is the regeneration failure of Module 4, and it shows up in the tail of the delay distribution in
# Section 5.3.)
#
# (d) $\dfrac{dY}{Y(1-Y)} = \alpha_p\,d\tau$, and $\dfrac{1}{Y(1-Y)} = \dfrac1Y + \dfrac{1}{1-Y}$, so $\ln\dfrac{Y}{1-Y} = \alpha_p\tau + c$.
# $Y(0) = \epsilon$ gives $c = \ln\dfrac{\epsilon}{1-\epsilon} = -\ln(d-1)$. So $\dfrac{Y}{1-Y} = \dfrac{e^{\alpha_p\tau}}{d-1}$, i.e.
# $Y = \dfrac{e^{\alpha_p\tau}}{d - 1 + e^{\alpha_p\tau}}$, which is Eq. 5.1. While $e^{\alpha_p\tau} \ll d$, $y = dY \approx e^{\alpha_p\tau}$.
#
# (e) $Y - Y^2 = Y^{(0)} + \epsilon Y^{(1)} - (Y^{(0)})^2 - 2\epsilon Y^{(0)}Y^{(1)} + \dots$ and $\epsilon\alpha_n(Y - \epsilon) = \epsilon\alpha_n Y^{(0)} + \dots$, so
# the $\epsilon^1$ terms give C12. At late times, $0 = \alpha_p(1-2)Y^{(1)} - \alpha_n$, so $Y^{(1)} = -\alpha_n/\alpha_p$ and
# $Y \to 1 - \epsilon\alpha_n/\alpha_p$. The off NMOS still leaks a little, so the output settles where the PMOS current,
# which shrinks as $V_{out} \to V_{dd}$, balances that leak.
# ### END SOLUTION

# %% [markdown]
# **Problem 5.2 [pen].** (a) Using Eq. 5.1, show that the output reaches $V_{dd}/2$ (i.e. $y = \sqrt d$) at
#
# $$ \tau_d = \frac{\ln(\sqrt d + 1)}{\alpha_p} \;\approx\; \frac{U_{dd}}{2\,\alpha_p}. \tag{5.2}$$
#
# (b) Convert to physical time using $\tau = t\,d\,I_0/(CV_T)$ and show that
# $t_d \approx \dfrac{C\,V_{dd}/2}{I_p\,e^{U_{dd}}}$. Interpret: $I_p e^{U_{dd}}$ is the PMOS's on-current, so the delay is
# "the charge needed to reach half swing, divided by the on-current", the classic $CV/I$.
#
# (c) Suppose a gate drives $C = 1$ fF at $V_{dd}=100$ mV with an on-current of 10 nA. Estimate $t_d$. How
# does $t_d$ change if $V_{dd}$ drops to 75 mV (same transistor)?

# %% [markdown]
# ### BEGIN SOLUTION
# (a) Set $y/d = d^{-1/2}$ in Eq. 5.1: $\sqrt d\,e^{\alpha_p\tau} = d - 1 + e^{\alpha_p\tau}$, so
# $e^{\alpha_p\tau}(\sqrt d-1) = d-1 = (\sqrt d - 1)(\sqrt d+1)$ and $e^{\alpha_p\tau_d} = \sqrt d + 1$. For $d\gg1$,
# $\ln(\sqrt d+1)\approx U_{dd}/2$.
#
# (b) $t_d = \tau_d\,CV_T/(d I_0) \approx \dfrac{U_{dd}}{2\alpha_p}\dfrac{CV_T}{e^{U_{dd}} I_0} = \dfrac{C V_{dd}/2}{I_p e^{U_{dd}}}$,
# using $U_{dd}V_T = V_{dd}$ and $\alpha_p I_0 = I_p$.
#
# (c) $t_d \approx (10^{-15}\cdot 0.05)/10^{-8} = 5$ ns. At 75 mV the on-current falls by $e^{-25/25.85}\approx 0.38$
# and the charge by $0.75$, so $t_d \approx 5 \times 0.75/0.38 \approx 9.9$ ns: the delay roughly doubles for a 25 mV drop.
# ### END SOLUTION

# %% [markdown]
# **Problem 5.3 [code].** Implement Eq. 5.2 and the waveform of [RU] Eq. C11, which is Eq. 5.1 with the carrying
# capacity $K_0$ you found in Problem 5.1(e):
#
# $$ \frac{y}{d} = \frac{K_0\,e^{\alpha_p\tau}}{K_0 d - 1 + e^{\alpha_p\tau}}, \qquad K_0 = 1 - \frac{\alpha_n}{d\,\alpha_p}. $$
#
# The checks compare your delay to the simulator at large $U_{dd}$, and the end point of the $K_0$ waveform to the
# true settled output (the VTC of Module 3, measured). Then compare waveforms at $U_{dd}=3$ and $U_{dd}=6$, and plot
# the relative error of Eq. 5.2 against $U_{dd}$.

# %%
def tau_d_rise(Udd, alpha_p):
    """Eq. 5.2 (the exact-in-the-logistic form, ln(sqrt(d) + 1) / alpha_p)."""
    ### BEGIN SOLUTION
    return np.log(np.sqrt(np.exp(Udd)) + 1) / alpha_p
    ### END SOLUTION


def logistic_rise(tau, Udd, alpha_n, alpha_p, corrected=True):
    """U_out(tau) from [RU] Eq. C11, with K0 from Eq. C13 if `corrected`, else K0 = 1."""
    ### BEGIN SOLUTION
    d = np.exp(Udd)
    K = 1 - alpha_n / (d * alpha_p) if corrected else 1.0
    e = np.exp(alpha_p * tau)
    return np.log(d * K * e / (K * d - 1 + e))
    ### END SOLUTION


Us = np.array([6.0, 8.0])
pt.check("tau_d (rising), large U_dd", tau_d_rise(Us, 1.0), [measure_step_delay(U, 1.0, 1.0) for U in Us], rtol=1e-2)
pt.check("K0 fixes the steady state", logistic_rise(200.0, 4.0, 2.0, 1.0),
         pt.measure_vtc(0.0, 4.0, 2.0, 1.0), rtol=1e-3)

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, U in zip(axs, [3.0, 6.0]):
    ts, v = pt.step_response(U, 1.0, 1.0, rising_output=True, t_end=12 / np.exp(U), n_times=400)
    tau = ts * np.exp(U)
    ax.plot(tau, v / U, "k", lw=3, alpha=0.35, label="project_ekv")
    ax.plot(tau, logistic_rise(tau, U, 1.0, 1.0, corrected=False) / U, "C0--", label="logistic, $K_0=1$")
    ax.plot(tau, logistic_rise(tau, U, 1.0, 1.0, corrected=True) / U, "C3:", lw=2, label="logistic, $K_0$ (C13)")
    ax.set_title(f"$U_{{dd}}={U:g}$"); ax.set_xlabel(r"$\tau$"); ax.set_ylabel(r"$V_{out}/V_{dd}$")
axs[0].legend(); plt.show()

U_grid = np.linspace(1.5, 10, 18)
sim = np.array([measure_step_delay(U, 1.0, 1.0) for U in U_grid])
plt.semilogy(U_grid, np.abs(tau_d_rise(U_grid, 1.0) / sim - 1), "o-", label=r"$\ln(\sqrt{d}+1)/\alpha_p$")
plt.semilogy(U_grid, np.abs(U_grid / 2 / sim - 1), "s-", label=r"$U_{dd}/(2\alpha_p)$")
plt.xlabel(r"$U_{dd}$"); plt.ylabel("relative error in delay"); plt.legend(); plt.show()

# %% [markdown]
# Two things to notice. First, the $K_0=1$ logistic climbs all the way to $V_{dd}$, while the real output stops a little
# short: the "off" NMOS still leaks a current $\sim I_n e^{0}$, and the output settles where the PMOS current, which
# shrinks as $V_{out}\to V_{dd}$, balances it. $K_0$ is the first-order (in $\epsilon$) correction to the carrying
# capacity (Problem 5.1(e)), which is all [RU] keeps of the next-order outer solution: it fixes the **end point** (this leakage
# floor is what costs static energy in Module 6) and barely changes the delay. Second, the error of Eq. 5.2 falls like
# $1/d = \epsilon$ (the cruder $U_{dd}/2\alpha_p$ only like $1/\sqrt d$): the expansion is excellent once $V_{dd}$ is a few $V_T$.
#
# ## 5.2 The falling output
#
# **Problem 5.4 [pen + code].** Now switch the input low → high ($x = d$), with the output starting high, $y(0) = d$.
# Eq. 3.1 becomes
#
# $$ \frac{dy}{d\tau} = \epsilon\,\alpha_p\left(y - \epsilon\,y^2\right) - \alpha_n\,(y - 1). $$
#
# Repeat the procedure of Problem 5.1, with the regimes the other way round.
#
# (a) *Inner regime: the output is still near $V_{dd}$.* Rescale $y = dY$ with $Y$ of order 1, and show that the leading
# order is $dY^{(0)}/d\tau = -\alpha_n Y^{(0)}$ ([RU] Eq. C14): exponential decay.
#
# (b) *Outer regime: the output is near ground,* $y$ of order 1. Show that the leading order is
# $dy^{(0)}/d\tau = -\alpha_n\,(y^{(0)} - 1)$ ([RU] Eq. C15). This time it is plain exponential relaxation, not a logistic.
#
# (c) *Stitch them together.* Show that the outer equation reduces to the inner one when $y \gg 1$, so one solution
# covers both. Solve the outer equation with $y(0) = d$ and show that the half-swing delay is
#
# $$ \tau_d = \frac{\ln(\sqrt d + 1)}{\alpha_n}. $$
#
# Rising and falling have the same form with $\alpha_p \leftrightarrow \alpha_n$. Implement it as `tau_d_fall`; the check
# is the simulator.

# %% [markdown]
# ### BEGIN SOLUTION
# (a) With $y = dY$: $d\,\dot Y = \epsilon\alpha_p(dY - dY^2) - \alpha_n(dY - 1)$, so $\dot Y = \epsilon\alpha_p(Y - Y^2) - \alpha_n(Y - \epsilon)$.
# At $\epsilon^0$: $\dot Y^{(0)} = -\alpha_n Y^{(0)}$.
#
# (b) With $y$ of order 1, the PMOS term carries a factor $\epsilon$, so at $\epsilon^0$: $\dot y^{(0)} = -\alpha_n(y^{(0)} - 1)$.
#
# (c) For $y \gg 1$, $y - 1 \approx y$, which is (a) multiplied by $d$. Solving: $y - 1 = (d-1)e^{-\alpha_n\tau}$. Setting
# $y=\sqrt d$: $e^{-\alpha_n\tau} = (\sqrt d-1)/(d-1) = 1/(\sqrt d+1)$, so $\tau_d = \ln(\sqrt d+1)/\alpha_n$.
# ### END SOLUTION

# %%
def tau_d_fall(Udd, alpha_n):
    """Half-swing delay of the falling output, in units of tau."""
    ### BEGIN SOLUTION
    return np.log(np.sqrt(np.exp(Udd)) + 1) / alpha_n
    ### END SOLUTION

pt.check("tau_d (falling), U_dd = 6, alpha_n = 1.5",
         tau_d_fall(6.0, 1.5), measure_step_delay(6.0, 1.5, 1.0, rising=False), rtol=1e-2)

# %% [markdown]
# **Problem 5.5 [explore, optional].** The approximations above are not actually necessary: at fixed $x$, the
# right-hand side of Eq. 3.1 is a *quadratic* in $y$, so the equation is separable and can be solved exactly
# ([RU] SM C.1 says so, then sensibly chooses not to). Write $dy/d\tau = -(\alpha_p/d)(y-y_+)(y-y_-)$ for the rising
# case, solve by partial fractions, and implement the exact rising delay. We'll use it below to tell apart
# *numerical* error from *physics* in the tail of the delay distribution.

# %% [markdown]
# ### BEGIN SOLUTION
# With $x=1$: $dy/d\tau = -(\alpha_p/d)y^2 + (\alpha_p - \alpha_n/d)y + \alpha_n/d$. Its roots are
# $y_\pm = \frac{d}{2\alpha_p}\left[b \pm \sqrt{b^2 + 4\alpha_p\alpha_n/d^2}\right]$, $b = \alpha_p - \alpha_n/d$
# ($y_+ \approx K_0 d$ is the settled output, $y_- < 0$ is unphysical). With $\Delta = y_+ - y_-$,
# $\frac{1}{(y-y_+)(y-y_-)} = \frac1\Delta\left[\frac{1}{y-y_+} - \frac{1}{y-y_-}\right]$, so
#
# $$ \tau = \frac{d}{\alpha_p\Delta}\left[\ln\frac{y_+-1}{1-y_-} - \ln\frac{y_+-y}{y-y_-}\right], $$
#
# and the delay is this at $y = \sqrt d$.
# ### END SOLUTION

# %%
def tau_d_rise_exact(Udd, alpha_n, alpha_p):
    ### BEGIN SOLUTION
    d = np.exp(Udd)
    b = alpha_p - alpha_n / d
    disc = np.sqrt(b**2 + 4 * alpha_p * alpha_n / d**2)
    yp, ym = (b + disc) * d / (2 * alpha_p), (b - disc) * d / (2 * alpha_p)
    y = np.sqrt(d)
    return d / (alpha_p * (yp - ym)) * (np.log((yp - 1) / (1 - ym)) - np.log((yp - y) / (y - ym)))
    ### END SOLUTION

a_test = np.array([0.15, 0.5, 1.0, 3.0])
pt.check("exact rising delay", tau_d_rise_exact(3.0, 1.0, a_test), measure_step_delay(3.0, 1.0, a_test), rtol=1e-4)

# %% [markdown]
# ## 5.3 Random transistors, random delays
#
# From Module 2: manufacturing variation makes each transistor's strength log-normal. In this module each
# transistor has its own strength with $\ln\alpha_{n/p} \sim \mathcal N(0, \sigma^2)$: $\sigma$ is the spread
# **per transistor** (the papers' $\sigma$ in [RU] Eq. D7; the $\sigma$ of the *ratio* $\alpha_n/\alpha_p$ in Module 4
# is $\sqrt2$ times larger).
#
# **Problem 5.6 [pen].** Take the rising delay $\tau_d = \tau_{med}/\alpha_p$ with $\tau_{med} = \ln(\sqrt d+1)$.
#
# (a) Show that $\ln\tau_d \sim \mathcal N(\ln\tau_{med}, \sigma^2)$: delays are log-normal too. What are the median
# and the mean? The mean exceeds the median by $e^{\sigma^2/2}$: variation makes gates **slower on average**. (In
# Module 6 you'll meet its twin: variation also makes them **leakier** on average, by the same factor. Together they
# are the $\sigma^2$ in [RU] Eq. 6.)
#
# (b) A dynamic (timing) error happens when the output hasn't crossed $V_{dd}/2$ by the time the clock samples it,
# at time $S$. Show that
#
# $$ P(\tau_d > S) = \Phi\!\left(-\frac{\ln(S/\tau_{med})}{\sigma}\right), $$
#
# and that the clock period required for a timing-error probability $p$ is $S_p = \tau_{med}\,e^{\sigma z}$ with
# $z = \Phi^{-1}(1-p)$.
#
# (c) With $\sigma = 0.6$: by what factor must the clock period exceed the median delay for $p = 10^{-3}$? For
# $p=10^{-9}$?

# %% [markdown]
# ### BEGIN SOLUTION
# (a) $\ln\tau_d = \ln\tau_{med} - \ln\alpha_p$, and $-\ln\alpha_p \sim \mathcal N(0,\sigma^2)$. Median $\tau_{med}$; mean
# $\tau_{med}\,E[e^{-\ln\alpha_p}] = \tau_{med}e^{\sigma^2/2}$.
#
# (b) $P(\tau_d > S) = P(-\ln\alpha_p > \ln(S/\tau_{med})) = 1 - \Phi(\ln(S/\tau_{med})/\sigma)$. Setting this to $p$:
# $\ln(S_p/\tau_{med})/\sigma = \Phi^{-1}(1-p) = z$.
#
# (c) $z(10^{-3}) = 3.09$, so $e^{0.6\cdot3.09} = 6.4\times$; $z(10^{-9}) = 6.0$, so $e^{3.6} = 37\times$. A single
# gate in a reliable processor would have to be clocked ~40× slower than its typical delay.
# ### END SOLUTION

# %% [markdown]
# **Problem 5.7 [code].** Monte Carlo: simulate $N=5000$ inverters at $U_{dd}=4$ with random $\alpha_p$ ($\sigma = 0.6$;
# keep $\alpha_n = 1$ so only the switching transistor varies), measure their rising delays with
# `measure_step_delay`, and
#
# 1. histogram $\ln\tau_d$ against the Gaussian of Problem 5.6;
# 2. tabulate the $1-p$ quantiles for $p = 10^{-1}, 10^{-2}, 10^{-3}$: Monte Carlo vs. $S_p$ from Problem 5.6, vs. the
#    exact formula of Problem 5.5 applied sample by sample.
#
# The simulation, histogram and table are given. Your part is `lognormal_quantile(p, tau_med, sigma)`, the $S_p$ of
# Problem 5.6: the delay that a fraction $p$ of gates exceed, when $\ln\tau_d \sim \mathcal N(\ln\tau_{med}, \sigma^2)$.

# %%
rng = np.random.default_rng(5)
Udd, sigma, N = 4.0, 0.6, 5000
alpha_p = np.exp(sigma * rng.standard_normal(N))
tau_mc = measure_step_delay(Udd, 1.0, alpha_p)
print("samples that never switched:", int(np.isnan(tau_mc).sum()))


def lognormal_quantile(p, tau_med, sigma):
    """S_p of Problem 5.6: the (1 - p) quantile of a log-normal delay with median tau_med and log-spread sigma."""
    ### BEGIN SOLUTION
    return tau_med * np.exp(sigma * norm.ppf(1 - p))
    ### END SOLUTION


tau_med = tau_d_rise(Udd, 1.0)
lt = np.log(tau_mc)
plt.hist(lt, bins=80, density=True, alpha=0.6, label="project_ekv Monte Carlo")
g = np.linspace(lt.min(), lt.max(), 300)
plt.plot(g, norm.pdf(g, np.log(tau_med), sigma), "k", label=r"$N(\ln\tau_{med}, \sigma^2)$")
plt.xlabel(r"$\ln\tau_d$"); plt.ylabel("density"); plt.legend(); plt.show()

tau_exact = tau_d_rise_exact(Udd, 1.0, alpha_p)
print(f"{'p':>6} {'Monte Carlo':>12} {'lognormal S_p':>14} {'exact formula':>14} {'# samples beyond':>17}")
for p in [1e-1, 1e-2, 1e-3]:
    q_mc = np.quantile(tau_mc, 1 - p)
    print(f"{p:>6.0e} {q_mc:>12.2f} {lognormal_quantile(p, tau_med, sigma):>14.2f} "
          f"{np.quantile(tau_exact, 1 - p):>14.2f} {int(np.sum(tau_mc > q_mc)):>17d}")
pt.check("S_p vs Monte Carlo at p = 0.1", lognormal_quantile(0.1, tau_med, sigma), np.quantile(tau_mc, 0.9), rtol=0.05)

# %%
pt.check("Monte Carlo median vs tau_med", np.median(tau_mc), tau_d_rise(Udd, 1.0), rtol=0.05)
pt.check("Monte Carlo mean vs tau_med * e^{sigma^2/2}", np.mean(tau_mc), tau_d_rise(Udd, 1.0) * np.exp(sigma**2 / 2), rtol=0.05)
pt.check("exact formula, sample by sample", tau_d_rise_exact(Udd, 1.0, alpha_p), tau_mc, rtol=1e-3)

# %% [markdown]
# Look at the table. The body of the distribution is log-normal, but the far tail is *heavier* than the log-normal
# prediction, and the exact formula, evaluated per sample, reproduces it. So the excess is physics, not noise:
# for the weakest PMOS draws the neglected NMOS leakage term $\alpha_n/(d\,\alpha_p)$ is no longer small, the weak PMOS
# has to *fight* the off NMOS, and the delay grows faster than $1/\alpha_p$. Push $\alpha_p$ down to
# $\sim \alpha_n/d$ and the output never reaches $V_{dd}/2$ at all: that is the regeneration failure of Module 4, seen
# from the time domain. [RU] calls the regime in between **near-static failure**.
#
# Also note the last column: at $p=10^{-3}$ the Monte Carlo quantile rests on ~5 samples. The relative error of a
# Monte Carlo estimate of a probability $p$ is about $1/\sqrt{Np}$; resolving $p=10^{-9}$ directly would need $\sim10^{11}$
# simulations. This is *why* the papers work so hard on analytical tail formulas ([RU] SM E).
#
# ## 5.4 Chains: the stage delay is not the step delay
#
# Signals pass through many gates between clock edges; [RU] calls the longest such path's length $\ell$. The obvious
# guess is that a path's delay is the sum of the step-response delays of its gates. Let's test it.

# %%
pt.draw_chain(4)

# %%
ell, N = 8, 2000
rng = np.random.default_rng(6)
an = np.exp(sigma * rng.standard_normal((N, ell)))
ap = np.exp(sigma * rng.standard_normal((N, ell)))
tau_chain = measure_chain_delay(Udd, an, ap)
print("samples that never switched:", int(np.isnan(tau_chain).sum()))

# the input falls, so stage 1's output RISES (PMOS), stage 2's FALLS (NMOS), and so on
alpha_sw = np.where(np.arange(ell) % 2 == 0, ap, an)       # the strength of each stage's switching transistor
step_sum = np.sum(tau_d_rise(Udd, alpha_sw), axis=-1)      # tau_d_rise and tau_d_fall have the same form
plt.scatter(step_sum, tau_chain, s=3, alpha=0.4)
lim = [0, np.nanmax(tau_chain)]
plt.plot(lim, lim, "k--", lw=1, label="chain = sum of step delays")
plt.xlabel("sum of single-stage step delays"); plt.ylabel("simulated chain delay"); plt.legend(); plt.show()
print(f"mean ratio chain / sum of step delays: {np.mean(tau_chain / step_sum):.3f}")

# %% [markdown]
# The chain is almost **twice** as slow as the sum of its parts, very consistently. Why?
#
# **Problem 5.8 [pen].** Consider stage $A$, whose output falls (strength $\alpha_A$ of its NMOS), driving stage $B$,
# whose output rises (strength $\alpha_B$ of its PMOS). Measure time from when $A$'s input switches.
#
# (a) From Problem 5.4, $A$'s output, which is $B$'s input, is $x_B(\tau) \approx 1 + (d-1)e^{-\alpha_A\tau}$. Using the
# inner equation for $B$, $d\ln y_B/d\tau = \alpha_B / x_B(\tau)$, show that
#
# $$ \ln y_B(\tau) = \frac{\alpha_B}{\alpha_A}\ln\frac{e^{\alpha_A\tau} + d - 1}{d}. $$
#
# (b) Show that for $d \gg 1$, $B$'s output reaches $V_{dd}/2$ at $\tau \approx U_{dd}/\alpha_A + U_{dd}/(2\alpha_B)$.
#
# (c) Interpret: in subthreshold, $B$'s PMOS current is exponential in its gate voltage, so it is barely on until its input
# has swung (almost) **all the way**, not halfway. Each stage waits for its driver's *full* swing, a time
# $\approx U_{dd}/\alpha$, twice the half-swing delay. Write the resulting model for an $\ell$-stage chain:
#
# $$ \tau_\ell \approx U_{dd}\left(\sum_{j=1}^{\ell-1}\frac{1}{\alpha_j} + \frac{1}{2\alpha_\ell}\right), \tag{5.3}$$
#
# with $\alpha_j$ the switching transistor of stage $j$.

# %% [markdown]
# ### BEGIN SOLUTION
# (a) $\int_0^\tau \frac{d\tau'}{1+(d-1)e^{-a\tau'}} = \int_0^\tau \frac{e^{a\tau'}d\tau'}{e^{a\tau'}+d-1} = \frac1a\ln\frac{e^{a\tau}+d-1}{d}$;
# multiply by $\alpha_B$ (with $a=\alpha_A$, and $\ln y_B(0) = 0$).
#
# (b) Set $\ln y_B = U_{dd}/2$: $e^{\alpha_A\tau} + d - 1 = d\cdot d^{\alpha_A/(2\alpha_B)}$. For $d\gg1$ the left side is
# dominated by $e^{\alpha_A\tau}$, so $\alpha_A\tau \approx U_{dd} + U_{dd}\alpha_A/(2\alpha_B)$.
#
# (c) Stage $j<\ell$ contributes its full-swing time $U_{dd}/\alpha_j$; the last one is measured at half swing,
# $U_{dd}/(2\alpha_\ell)$. Compared with $\sum_j U_{dd}/(2\alpha_j)$ this is a factor $\approx 2(\ell-\tfrac12)/\ell$.
# ### END SOLUTION

# %%
def chain_model(Udd, alpha_sw):
    """Eq. 5.3; alpha_sw has shape batch + (ell,)."""
    ### BEGIN SOLUTION
    return Udd * (np.sum(1 / alpha_sw[..., :-1], axis=-1) + 0.5 / alpha_sw[..., -1])
    ### END SOLUTION

ratio = tau_chain / chain_model(Udd, alpha_sw)
print(f"chain / model: mean {np.mean(ratio):.3f}, std {np.std(ratio):.3f}")
pt.check("full-swing chain model (on average)", np.mean(ratio), 1.0, rtol=0.03)

# %% [markdown]
# Good to a few percent per sample. (Where does the remaining scatter come from? Try $U_{dd}=6$.)
#
# **Lesson for interconnect.** When the wire's own resistance is negligible (Module 7 discusses when), a repeated wire
# *is* a chain of inverters, each loaded by a segment of wire. If you design repeaters by adding up
# step-response delays you'll be off by nearly a factor of two in subthreshold, because of the exponential sensitivity
# to the input waveform. When you read how [RU] defines per-gate delays for NAND chains (SM C.3, Eqs. C29 and C56,
# and the sum in Eq. D3), check what input waveform each gate is assumed to see.
#
# ## 5.5 The delay distribution of a long path
#
# Eq. 5.3 makes $\tau_\ell$ a (weighted) sum of $\ell$ independent log-normals. For large $\ell$, the central limit
# theorem suggests it is roughly Gaussian.
#
# **Problem 5.9 [pen].** (a) Ignoring the half-weight of the last stage, $\tau_\ell \approx U_{dd}\sum_{j=1}^{\ell}1/\alpha_j$.
# Show that its mean and standard deviation are
#
# $$ m_\ell = \ell\,U_{dd}\,e^{\sigma^2/2}, \qquad s_\ell = \sqrt{\ell}\,U_{dd}\,e^{\sigma^2/2}\sqrt{e^{\sigma^2}-1}. $$
#
# (b) If $\tau_\ell$ were Gaussian, the clock period for timing-error probability $p$ would be $S = m_\ell + z\,s_\ell$.
# Show that the required **fractional margin** is
#
# $$ \xi \equiv \frac{S}{m_\ell} - 1 = \frac{z}{\sqrt\ell}\sqrt{e^{\sigma^2}-1} \;\approx\; \frac{z\,\sigma}{\sqrt\ell}. $$
#
# Compare with [RU] main-text Eq. 7: identify the $z/\sqrt\ell$ and the $\sigma$. The paper's $\sigma_{in}$ adds a floor of
# variability from *which sequence* of switching events a NAND path happens to execute (see the discussion after [RU]
# Eq. 13); every stage of an inverter chain does the same kind of event, so here $\sigma_{in}=0$.
#
# (c) The CLT ignores skew, and log-normals are very right-skewed. The standard first correction (Cornish–Fisher)
# is $S \approx m_\ell + s_\ell\left[z + \tfrac{\gamma_\ell}{6}(z^2-1)\right]$, where $\gamma_\ell = \kappa_3/s_\ell^3$ is the skewness of
# $\tau_\ell$. Show that $\gamma_\ell = \gamma_1/\sqrt\ell$, where $\gamma_1$ is the skewness of a single $1/\alpha$. Compare with
# [RU] Eq. D11, $T_q \approx m_\ell + z_q s_\ell + \eta_\ell s_\ell(z_q^2-1)$: what is $\eta_\ell$? This is where the $\eta$ term in
# [RU] Eq. 7 comes from.

# %% [markdown]
# ### BEGIN SOLUTION
# (a) For $X = 1/\alpha$ with $\ln X\sim\mathcal N(0,\sigma^2)$: $E[X] = e^{\sigma^2/2}$, $E[X^2] = e^{2\sigma^2}$, so
# ${\rm Var}X = e^{\sigma^2}(e^{\sigma^2}-1)$. Means add; for independent terms variances add.
#
# (b) $\xi = z\,s_\ell/m_\ell = (z/\sqrt\ell)\sqrt{e^{\sigma^2}-1}$, and $e^{\sigma^2}-1\approx\sigma^2$ for small $\sigma$. [RU] Eq. 7 has
# $\xi \propto \sqrt{\sigma^2+\sigma_{in}^2}\,(z/\sqrt\ell)(1 + \eta z/\sqrt\ell)$: the same $z/\sqrt\ell$ averaging and the same
# $\sigma$, plus a skew correction.
#
# (c) Cumulants of independent sums add: $\kappa_3(\tau_\ell) = \ell\kappa_3(X)$ and $s_\ell^3 = \ell^{3/2}{\rm Var}(X)^{3/2}$, so
# $\gamma_\ell = \gamma_1/\sqrt\ell$. Matching to D11: $\eta_\ell = \gamma_\ell/6 = \gamma_1/(6\sqrt\ell)$. Then
# $\xi = (s_\ell/m_\ell)[z + \eta_\ell(z^2-1)] \approx (z/\sqrt\ell)\sqrt{e^{\sigma^2}-1}\,[1 + (\gamma_1/6)z/\sqrt\ell]$ for $z\gg1$:
# the structure of [RU] Eq. 7, with $\eta \sim \gamma_1/6$.
# ### END SOLUTION

# %% [markdown]
# **Problem 5.10 [code].** Test both predictions against the chain Monte Carlo. Compute $m_\ell$, $s_\ell$ and $\gamma_\ell$ of the
# model Eq. 5.3 *exactly* (keep the last stage's weight $\tfrac12$: for weights $w_j$, the $k$-th cumulant is
# $U_{dd}^k\,\kappa_k(X)\sum_j w_j^k$, and the raw moments of $X$ are $E[X^k] = e^{k^2\sigma^2/2}$), then compare the
# $1-p$ quantiles of the simulated `tau_chain` with the Gaussian and the skew-corrected estimates.
#
# Write two functions:
#
# * `chain_delay_stats(Udd, sigma, ell)`, returning `(m, s, gamma)`: the mean, standard deviation and skewness of
#   $\tau_\ell$ under Eq. 5.3, with every $\ln\alpha_j \sim \mathcal N(0, \sigma^2)$;
# * `skew_corrected_quantile(p, m, s, gamma)`: the Cornish–Fisher estimate of the $1-p$ quantile from Problem 5.9(c).
#
# The cell compares them with the Monte Carlo and prints the table.

# %%
def chain_delay_stats(Udd, sigma, ell):
    """(mean, standard deviation, skewness) of the chain delay of Eq. 5.3 with ln alpha_j iid N(0, sigma^2)."""
    ### BEGIN SOLUTION
    m1, m2, m3 = (np.exp(k**2 * sigma**2 / 2) for k in (1, 2, 3))      # raw moments of X = 1/alpha
    k1, k2, k3 = m1, m2 - m1**2, m3 - 3 * m1 * m2 + 2 * m1**3           # its first three cumulants
    w = np.r_[np.ones(ell - 1), 0.5]
    m = Udd * k1 * w.sum()
    s = np.sqrt(Udd**2 * k2 * np.sum(w**2))
    return m, s, Udd**3 * k3 * np.sum(w**3) / s**3
    ### END SOLUTION


def skew_corrected_quantile(p, m, s, gamma):
    """Cornish-Fisher estimate of the (1 - p) quantile of a variable with mean m, std s and skewness gamma."""
    ### BEGIN SOLUTION
    z = norm.ppf(1 - p)
    return m + s * (z + gamma / 6 * (z**2 - 1))
    ### END SOLUTION


m_l, s_l, gamma_l = chain_delay_stats(Udd, sigma, ell)
pt.check("chain mean vs Monte Carlo", m_l, np.mean(tau_chain), rtol=0.05)
pt.check("chain std vs Monte Carlo", s_l, np.std(tau_chain), rtol=0.1)
print(f"m = {m_l:.2f} (MC {np.mean(tau_chain):.2f}),  s = {s_l:.2f} (MC {np.std(tau_chain):.2f}),  "
      f"skewness = {gamma_l:.2f} (MC {np.mean((tau_chain - tau_chain.mean())**3) / tau_chain.std()**3:.2f})")
print(f"{'p':>6} {'Monte Carlo':>12} {'Gaussian':>10} {'skew-corrected':>15}")
for p in [1e-1, 1e-2, 1e-3]:
    z = norm.ppf(1 - p)
    print(f"{p:>6.0e} {np.quantile(tau_chain, 1 - p):>12.1f} {m_l + z * s_l:>10.1f} "
          f"{skew_corrected_quantile(p, m_l, s_l, gamma_l):>15.1f}")

# %% [markdown]
# The Gaussian estimate is fine in the body and increasingly optimistic in the tail; the skew correction recovers most of
# the gap. For the far tails relevant to real error budgets even this runs out of steam, which is what the cumulant-matched
# shifted log-normal of [RU] SM D.1 (Eq. D9) and the tail law of [RU] SM E are for.
#
# **Problem 5.11 [explore].** Write `fractional_margin(p, ell, sigma, Udd)`: the fractional margin
# $\xi = (S - m_\ell)/m_\ell$, with $S$ the skew-corrected $1-p$ quantile, using your two functions above. The cell plots
# $\xi$ against $\ell$ for $p = 10^{-3}$ and $10^{-6}$ at $\sigma = 0.6$. Longer paths need *relatively* less margin,
# since their delays average out. Why does that make deep pipelines with long stages attractive at low voltage, and
# what does it cost? (Module 6.)

# %%
def fractional_margin(p, ell, sigma, Udd=4.0):
    """xi = (skew-corrected (1 - p) quantile - mean) / mean, for the Eq. 5.3 chain of ell stages."""
    ### BEGIN SOLUTION
    m, s, gamma = chain_delay_stats(Udd, sigma, ell)
    return (skew_corrected_quantile(p, m, s, gamma) - m) / m
    ### END SOLUTION


ells = np.arange(2, 101)
for p in [1e-3, 1e-6]:
    plt.loglog(ells, [fractional_margin(p, l, 0.6) for l in ells], label=f"$p = 10^{{{int(np.log10(p))}}}$")
plt.xlabel(r"path length $\ell$"); plt.ylabel(r"fractional margin $\xi$"); plt.legend(); plt.show()

# %% [markdown]
#
# ## Summary
#
# * Switching splits into an inner regime (exponential growth of $e^{U_{out}}$; $U_{out}$ climbs linearly) and an outer
#   regime (saturation). For the rising output the leading-order equation is exactly logistic.
# * Single-gate delay: $\tau_d = \ln(\sqrt d+1)/\alpha \approx U_{dd}/(2\alpha)$, i.e. $t_d \approx (CV_{dd}/2)/I_{on}$, which is
#   exponentially sensitive to $V_{dd}$ and to the transistor's strength.
# * With log-normal strengths, delays are log-normal (slower on average by $e^{\sigma^2/2}$); a timing-error rate $p$ needs a
#   clock $e^{\sigma z}$ times the median. The far tail is heavier still, because weak gates fight leakage (near-static failure).
# * In a chain each stage waits for its driver's *full* swing: path delay $\approx U_{dd}\sum 1/\alpha_j$, about twice the sum
#   of step delays.
# * Path delays average: the margin falls like $z\sigma/\sqrt\ell$, plus a skew correction $\propto z^2/\ell$. That is the
#   structure of [RU] Eq. 7.
#
# **Reading now:** [RU] SM Sec. C.1 (all of it), Sec. B.1 (the critical-path picture), Sec. D up to Eq. D11; main-text
# discussion around Eq. 7.
