# %% [markdown]
# # Module 1 — The subthreshold transistor: a voltage-controlled current source
#
# **Goals.** By the end of this module you should be able to
#
# 1. read the subthreshold I–V curves of NMOS and PMOS transistors, and say what each factor in them means;
# 2. name the three numbers that matter for logic: how fast the current saturates in $V_{ds}$, how steeply it rises
#    with $V_g$ (the subthreshold slope), and the on/off ratio;
# 3. rewrite the I–V curves in the exponentiated variables $x = e^{U}$ used throughout the papers.
#
# **You need** Module 0. It helps to have met the Boltzmann factor $e^{-E/k_BT}$, but it isn't required.
#
# > **In the papers.** The I–V curves below are [SD] SM Eqs. A2–A4, which everything else is built on. [SD] SM
# > Sec. A.1 derives them from the physics of the channel (the Poisson–Boltzmann equation). You don't need that
# > derivation for this project; read it if you want to know where the formulas come from.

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
# ## 1.1 Four terminals, one knob
#
# A MOSFET has a **source**, a **drain**, a **gate** and a body (which in digital logic is tied to the source, so we
# ignore it). Current flows between source and drain through a thin *channel* just under the gate. The gate is
# insulated, so it draws no current; it controls the channel's conductivity through its voltage alone.
#
# * In an **NMOS** the carriers are electrons. Raising the gate voltage relative to the source turns it on.
# * A **PMOS** is the mirror image: the carriers are holes, and *lowering* the gate relative to the source turns it on.

# %%
pt.draw_transistors()

# %% [markdown]
# Textbooks usually describe a transistor as a switch that turns on when $V_{gs}$ exceeds a *threshold voltage*
# $V_{th}$ of a few hundred mV, followed by a "square law" for the current. **Forget that picture for this project.** We
# operate with $V_{dd}$ of only a few $V_T$, below threshold, where the physics is different and, conveniently,
# simpler.
#
# ## 1.2 The subthreshold I–V curves
#
# **The NMOS.** Below threshold the channel holds very few electrons, and an electron in the source must climb an
# energy barrier to get into it. The gate sits above the channel like one plate of a capacitor, and raising the gate
# voltage lowers the barrier. Electrons cross the barrier by thermal agitation, so the crossing rate carries a
# Boltzmann factor $e^{-E/k_B T}$. A barrier of height $E = eV$ gives $e^{-V/V_T}$: the rate drops by a factor of $e$
# for every $V_T$ of barrier height. (This is why $V_T$ is the natural unit of voltage, and why we measure voltages in
# it, $U = V/V_T$, as set up in Module 0.) Electrons in the source therefore flow through the channel
# to the drain at a rate proportional to $e^{U_g - U_s}$. Electrons in the drain see the same barrier from the other
# side and flow *back* at a rate proportional to $e^{U_g - U_d}$. The current is the difference between the two:
#
# $$ I_{ds} = I_n\left(e^{U_g - U_s} - e^{U_g - U_d}\right) = I_n\, e^{U_g - U_s}\left(1 - e^{U_s - U_d}\right). \tag{1.1}$$
#
# (Electrons flowing from source to drain carry conventional current from drain to source, hence $I_{ds}$.)
#
# The prefactor $I_n$ is the transistor's **strength**. It is proportional to the channel's width-to-length ratio,
# which designers choose, and to $e^{-V_{th}/V_T}$, where the threshold voltage $V_{th}$ is set by manufacturing.
# Module 2 is about what happens because $V_{th}$ is not quite the same for every transistor.
#
# **The PMOS** is the mirror image: flip the sign of every voltage. Its source-to-drain current is
#
# $$ I_{sd} = I_p\, e^{U_s - U_g}\left(1 - e^{U_d - U_s}\right), \tag{1.2}$$
#
# which is on when the gate is *below* the source.
#
# Here are both as code. (`project_ekv` uses exactly these equations.)

# %%
def nmos_current(Ug, Us, Ud, I_n=1.0):
    """Eq. 1.1: drain-to-source current of an NMOS, all voltages in units of V_T."""
    return I_n * np.exp(Ug - Us) * (1 - np.exp(Us - Ud))


def pmos_current(Ug, Us, Ud, I_p=1.0):
    """Eq. 1.2: source-to-drain current of a PMOS, all voltages in units of V_T."""
    return I_p * np.exp(Us - Ug) * (1 - np.exp(Ud - Us))

# %% [markdown]
# ### Reading the curves
#
# Engineers look at a transistor's I–V curve in two standard ways:
#
# * the **output characteristic** (left column): current against the *drain* voltage, one curve per gate voltage,
#   on a linear axis;
# * the **transfer characteristic** (right column): current against the *gate* voltage, one curve per drain voltage,
#   on a log axis.
#
# The top row is an NMOS with its source at ground. The bottom row is a PMOS with its source at the supply,
# $U_{dd} = 6$. This is exactly how the two sit in the inverter of Module 3. The axis along the top of each panel gives
# the same voltage in mV at 300 K.
#
# Before moving on, find three things in the figure:
#
# 1. the output curves go **flat** once the drain is a few $V_T$ away from the source;
# 2. the transfer curves are **straight lines** on the log axis, so the current is exponential in the gate voltage;
# 3. the PMOS row is the NMOS row **reflected** about $U_{dd}/2$: the PMOS turns on as its gate goes *down*, and
#    conducts when its drain is *below* $U_{dd}$.

# %%
VT_mV = 1e3 * pt.thermal_voltage(300.0)
Udd = 6.0
u = np.linspace(0.0, Udd, 300)

fig, axs = plt.subplots(2, 2, figsize=(11, 7.6))
# NMOS, source at 0
for Ug in [0, 1, 2, 3]:
    axs[0, 0].plot(u, nmos_current(Ug, 0.0, u), label=f"$U_g={Ug}$")
axs[0, 0].set_xlabel(r"drain voltage $U_d$"); axs[0, 0].set_ylabel(r"$I_{ds}$ [$I_n$]")
axs[0, 0].set_title("NMOS, source at 0: output characteristic", pad=24)
for Ud in [0.25, 1.0, 4.0]:
    axs[0, 1].semilogy(u, nmos_current(u, 0.0, Ud), label=f"$U_d={Ud:g}$")
axs[0, 1].set_xlabel(r"gate voltage $U_g$"); axs[0, 1].set_ylabel(r"$I_{ds}$ [$I_n$]")
axs[0, 1].set_title("NMOS, source at 0: transfer characteristic", pad=24)
# PMOS, source at U_dd
for Ug in [Udd, Udd - 1, Udd - 2, Udd - 3]:
    axs[1, 0].plot(u, pmos_current(Ug, Udd, u), label=f"$U_g={Ug:g}$")
axs[1, 0].set_xlabel(r"drain voltage $U_d$"); axs[1, 0].set_ylabel(r"$I_{sd}$ [$I_p$]")
axs[1, 0].set_title(f"PMOS, source at $U_{{dd}}={Udd:g}$: output characteristic", pad=24)
for Ud in [Udd - 0.25, Udd - 1.0, Udd - 4.0]:
    axs[1, 1].semilogy(u, pmos_current(u, Udd, Ud), label=f"$U_d={Ud:g}$")
axs[1, 1].set_xlabel(r"gate voltage $U_g$"); axs[1, 1].set_ylabel(r"$I_{sd}$ [$I_p$]")
axs[1, 1].set_title(f"PMOS, source at $U_{{dd}}={Udd:g}$: transfer characteristic", pad=24)
for ax in axs.flat:
    ax.legend(fontsize=9)
    top = ax.secondary_xaxis("top", functions=(lambda x: x * VT_mV, lambda mv: mv / VT_mV))
    top.set_xlabel("mV", fontsize=9, labelpad=2)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 1.3 Reading Eq. 1.1
#
# The three features you spotted in the figure are the properties of a subthreshold transistor that the rest of the
# course relies on. Each follows from Eq. 1.1 in a line or two.
#
# **Problem 1.1 [pen].**
#
# 1. **Saturation.** With the source at 0, show that $I_{ds} = I_{sat}\,(1 - e^{-U_{ds}})$, where $I_{sat}$ depends
#    only on the gate. How many $V_T$ (and how many mV at 300 K) of $V_{ds}$ until the current is within 1% of
#    $I_{sat}$? In the textbook (above-threshold) picture, saturation needs $V_{ds} > V_{gs} - V_{th}$, often hundreds
#    of mV. What sets the scale here instead, and why does that matter for a logic gate with $V_{dd}$ of only a few
#    $V_T$?
# 2. **The subthreshold slope.** In saturation, by what factor does the current grow per $V_T$ of gate voltage?
#    Device engineers quote the *subthreshold slope* $S$, the gate voltage needed for a factor of 10 in current. Show
#    that $S = V_T \ln 10 \approx 60$ mV/decade at 300 K, *whatever the transistor's size or technology*.
# 3. **Real transistors.** In a real device the gate doesn't control the channel perfectly: part of its voltage is
#    lost across a capacitive divider with the substrate. The full form of [SD] SM Eq. A2 includes a **slope factor**
#    $n \ge 1$ to account for this:
#
#    $$ I_{ds} = I_n\, e^{(U_g - U_s)/n}\left(1 - e^{U_s - U_d}\right). \tag{1.3}$$
#
#    What is $S$ now? Older bulk transistors show 70–90 mV/decade; what range of $n$ is that? Does $n$ change your
#    answer to part 1? (Modern FinFET and gate-all-around devices, with better gate control, approach $n \approx 1$,
#    which is why the papers and the rest of this course set $n = 1$; see [SD] SM Sec. A, the paragraph after Eq. A4.)
# 4. **Symmetry.** Using the forward-minus-backward form of Eq. 1.1, show that the current vanishes when
#    $V_d = V_s$, whatever the gate does, and that swapping the source and drain voltages reverses the current. Which
#    terminal is "the source", then?
# 5. **Only differences matter, and the PMOS mirror.** Show that raising $U_g$, $U_s$ and $U_d$ by the same amount
#    leaves Eq. 1.1 unchanged. Then show that a PMOS with its source at $U_{dd}$ carries
#    $I_{sd}(U_g, U_d) = I_p\, e^{U'_g}\left(1 - e^{-U'_d}\right)$ with $U' = U_{dd} - U$: exactly an NMOS with its source
#    at 0, seen in reflected voltages. This is the reflection about $U_{dd}/2$ in the figure, and it is why Module 3's
#    inverter is symmetric when $I_n = I_p$.

# %% [markdown]
# ### BEGIN SOLUTION
# 1. With $U_s = 0$, Eq. 1.1 is $I_n e^{U_g}\,(1 - e^{-U_{ds}})$, so $I_{sat} = I_n e^{U_g}$. The fraction
#    $1 - e^{-U_{ds}}$ is within 1% of 1 once $U_{ds} > \ln 100 \approx 4.6$, i.e. $\approx 119$ mV at 300 K, whatever
#    the gate does. Only temperature sets that scale: the backward flow from the drain dies off as $e^{-U_{ds}}$, so a
#    few $V_T$ of drain bias shuts it off. That is why a gate with $V_{dd}$ of only a few $V_T$ can still pull its
#    output to within a few $V_T$ of the rails.
# 2. $U_g$ enters only through $e^{U_g}$: a factor of $e \approx 2.72$ per $V_T$. A factor of 10 needs
#    $\Delta U_g = \ln 10$, so $S = V_T \ln 10 = 59.5$ mV/decade at 300 K. Nothing about the device appears.
# 3. One decade needs $\Delta U_g = n \ln 10$, so $S = n V_T \ln 10$. 70–90 mV/decade is
#    $n \approx 70/59.5 \approx 1.2$ to $90/59.5 \approx 1.5$. The drain enters only through $1 - e^{U_s - U_d}$, so
#    $n$ doesn't change saturation.
# 4. $I_{ds} = I_n(e^{U_g - U_s} - e^{U_g - U_d})$ is zero when $U_s = U_d$: the forward and backward flows are equal.
#    Swapping $U_s \leftrightarrow U_d$ swaps the two terms, which flips the sign. The device is symmetric:
#    whichever terminal is at the lower voltage acts as the source, and "source" and "drain" are just labels.
# 5. Eq. 1.1 depends only on $U_g - U_s$ and $U_s - U_d$, which a common shift leaves alone. For the PMOS,
#    Eq. 1.2 with $U_s = U_{dd}$ gives $I_p e^{U_{dd} - U_g}(1 - e^{U_d - U_{dd}}) = I_p e^{U'_g}(1 - e^{-U'_d})$.
#    That is Eq. 1.1 with source 0, gate $U'_g$ and drain $U'_d$.
# ### END SOLUTION

# %% [markdown]
# ## 1.4 On, off, and the exponentiated variables
#
# In a logic gate a transistor is either "on" (gate driven fully, $|U_{gs}| = U_{dd}$) or "off" ($U_{gs} = 0$).
#
# **Problem 1.2 [pen].**
#
# 1. Show that the ratio of saturated on- to off-current is $e^{U_{dd}}$. Evaluate it at $V_{dd} = 0.1$ V and $1$ V
#    (at 1 V the real device is above threshold and the formula no longer applies; real ratios there are
#    $10^5$–$10^6$). Why does a small on/off ratio mean leakage matters (Module 6)?
# 2. In the papers voltages enter through exponentials, so it pays to define $x_k = e^{U_k}$ and $d = e^{U_{dd}}$.
#    Rewrite Eq. 1.1 in terms of $x_g, x_s, x_d$, and show it is a *rational* function (a ratio of polynomials).
# 3. In an inverter (Module 3), the NMOS has its source at ground and the PMOS has its source at $V_{dd}$; both gates
#    are at the input ($x = e^{U_{in}}$) and both drains at the output ($y = e^{U_{out}}$). Write both currents in
#    terms of $x, y, d$. Module 3 starts from exactly these two expressions.

# %% [markdown]
# ### BEGIN SOLUTION
# 1. On: $I_n e^{U_{dd}}$; off: $I_n e^0$; ratio $e^{U_{dd}} = d$. At 0.1 V ($3.9\,V_T$) it is only $\approx 48$; at 1 V the
#    formula would give $e^{38.7}\approx 6\times10^{16}$. With an on/off ratio of ~50, an idle gate leaks ~2% of its
#    switching current all the time. Over a long clock period, that leakage costs real energy.
# 2. $I_{ds} = I_n \dfrac{x_g}{x_s}\left(1 - \dfrac{x_s}{x_d}\right) = I_n \dfrac{x_g (x_d - x_s)}{x_s x_d}$.
# 3. NMOS ($x_s = 1$, $x_g = x$, $x_d = y$): $I_n\, x\,(1 - 1/y)$. PMOS ($x_s = d$, $x_g = x$, $x_d = y$):
#    $I_p\,(d/x)(1 - y/d)$. Setting them equal and clearing denominators gives a polynomial equation for $y$.
#    That is Module 3's quadratic transfer curve.
# ### END SOLUTION

# %%
def inverter_currents_xy(x, y, d, I_n=1.0, I_p=1.0):
    """Problem 1.2.3: (NMOS current, PMOS current) in an inverter, in terms of x = e^{U_in}, y = e^{U_out}, d = e^{U_dd}."""
    ### BEGIN SOLUTION
    return I_n * x * (1 - 1 / y), I_p * d / x * (1 - y / d)
    ### END SOLUTION


# compare with your nmos_current / pmos_current (already checked against the simulator) in the inverter configuration
Udd, Uin, Uout = 4.0, np.linspace(0, 4, 9)[:, None], np.linspace(0, 4, 9)[None, :]
i_n, i_p = inverter_currents_xy(np.exp(Uin), np.exp(Uout), np.exp(Udd), 0.8, 1.7)
pt.check("NMOS current in x, y, d", i_n, nmos_current(Uin, 0.0, Uout, 0.8), rtol=1e-10, atol=1e-14)
pt.check("PMOS current in x, y, d", i_p, pmos_current(Uin, Udd, Uout, 1.7), rtol=1e-10, atol=1e-14)

# %% [markdown]
# ## 1.5 Looking ahead: the threshold voltage is random
#
# Section 1.2 said the strength goes like $I_n \propto e^{-V_{th}/V_T}$, with the threshold voltage $V_{th}$ set by
# atomic-scale details of how the device was made: how many dopant atoms ended up under the gate, the exact
# oxide thickness, and so on. These vary randomly from transistor to transistor, with a spread $\sigma_{V_{th}}$ of
# roughly 10–40 mV for small devices.
#
# **Problem 1.3 [pen].** By what factor does a $+1\sigma$ shift of $V_{th}$ change $I_n$ if $\sigma_{V_{th}} = 26$ mV? A
# $3\sigma$ shift? Compare with the effect of the same shift on a transistor operated far above threshold, where
# the current is roughly $\propto (V_{gs}-V_{th})^2$ with $V_{gs}-V_{th}\approx 0.5$ V.

# %% [markdown]
# ### BEGIN SOLUTION
# $26$ mV is $\approx 1\,V_T$, so $1\sigma$ changes $I_n$ by a factor $e \approx 2.7$ and $3\sigma$ by $e^3 \approx 20$. Above
# threshold, $(0.474/0.5)^2 \approx 0.90$: a 10% change. The exponential that makes subthreshold logic efficient also
# makes it exponentially sensitive to variation. Module 2 turns this into probability distributions.
# ### END SOLUTION

# %% [markdown]
# ## Summary
#
# * Below threshold, a transistor is a barrier that electrons cross by thermal activation. Forward minus backward
#   flow gives $I_{ds} = I_n e^{U_g-U_s}(1-e^{U_s-U_d})$ (NMOS) and its mirror image for the PMOS.
# * Saturation in $V_{ds}$ takes only ~$4.6\,V_T$ regardless of the gate. The current rises by $e$ per $V_T$ of gate
#   voltage (60 mV/decade for $n=1$).
# * The on/off ratio is only $e^{U_{dd}}$, so leakage matters. The strength $I_n \propto e^{-V_{th}/V_T}$ makes variation
#   matter exponentially.
# * In exponentiated variables ($x = e^{U}$, $d = e^{U_{dd}}$) the I–V curves are rational functions. That is what makes
#   the inverter analysis of Module 3 tractable.
#
# **Reading now:** [SD] SM Sec. A (Eqs. A1–A4). Optional: Sec. A.1, which derives the same curves from the
# Poisson–Boltzmann equation.
