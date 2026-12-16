# %% [markdown]
# # Module 7 — Wires: models of interconnect, and where the research starts
#
# **Goals.** By the end of this module you should be able to
#
# 1. derive the distributed RC model of a wire, and recognize it as a diffusion equation;
# 2. simulate a wire driven by a subthreshold transistor, and find when the wire's resistance matters and when it is
#    just a capacitor;
# 3. say which wire model applies for a given metal layer and driver, and what that means for repeaters;
# 4. state the open questions about energy and reliability in interconnect that your project starts from.
#
# **You need** Module 0 (an RC circuit; charging through any conductor costs $CV_{dd}^2$), Module 1 (the I–V curves),
# Module 5 (delay $\approx CV_{dd}/2I_{on}$; chains) and Module 6 (the energy–reliability toy model).
#
# > **In the papers.** Neither paper treats wires yet. Start from the paragraph of the [RU] main text that begins
# > *"These results are extremely encouraging…"*, which argues that interconnect obeys the same physics. For the
# > static-failure side you will want the cluster law of [SD] main text Eq. 3 and Fig. 2, and Module 4, Section 4.5.

# %%
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent))   # makes pset_tools importable
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import pset_tools as pt
plt.style.use("default")   # white backgrounds, even in dark-themed editors like PyCharm
pt.setup_plots()          # a few readability tweaks on top

# %% [markdown]
# ## 7.1 Why wires
#
# Most of the energy in an AI accelerator is spent moving data, not computing on it. [RU] argues that the same physics
# (exponential sensitivity to $V_{th}$, delay tails, regeneration) governs interconnect, so a relation like Eq. 4 should
# exist for wires too. Nobody has derived it yet. This module is where you start.
#
# Before you can do that, you need a model of the wire itself. So far every wire in this course has been a lumped
# capacitor: one node, one voltage. A real wire also has resistance, spread along its whole length. Whether that
# resistance matters depends on the wire *and* on the transistor driving it, so this module gives you the standard
# models and a way to decide between them.
#
# ## 7.2 The distributed RC line
#
# Describe a wire of length $L$ by its resistance $r$ and capacitance $c$ **per unit length**. Let $V(x,t)$ be the voltage at
# position $x$ along it, and $I(x,t)$ the current flowing along it in the $+x$ direction.

# %% [markdown]
# **Problem 7.1 [pen]. The wire is a diffusion equation.**
#
# (a) Cut out a short piece of wire between $x$ and $x + \Delta x$. It has resistance $r\Delta x$ along it and capacitance
# $c\Delta x$ to ground. Use Ohm's law on the piece to show $I = -\dfrac{1}{r}\dfrac{\partial V}{\partial x}$ as $\Delta x \to 0$.
#
# (b) Charge conservation on the piece: its capacitor charges by whatever current flows in at $x$ minus what flows out at
# $x + \Delta x$. Show $c\,\dfrac{\partial V}{\partial t} = -\dfrac{\partial I}{\partial x}$, and combine with (a) to get
#
# $$ \frac{\partial V}{\partial t} = \frac{1}{rc}\,\frac{\partial^2 V}{\partial x^2}. $$
#
# This is the **diffusion equation** (the heat equation), with diffusion constant $1/(rc)$. A voltage step at one end
# spreads along the wire the way heat spreads along a rod. (For a single lumped capacitor, which is what this replaces,
# you would have had $C\,dV/dt = I$.)
#
# (c) *Dimensional analysis.* The only combination of $r$, $c$ and $L$ with units of time is $rcL^2$ (check this). So the
# time for a step at the near end to reach the far end is some number times $rcL^2 = R_wC_w$, where $R_w = rL$ and
# $C_w = cL$ are the wire's total resistance and capacitance. The code below finds the number: $0.38$, for the far end to
# reach half the step. The delay grows like $L^2$. What happens to that part of the delay if you cut the wire into $k$
# equal pieces, each driven by its own repeater? This is why repeaters are used in conventional chips.
#
# (d) Does the wire's resistance change the **energy** of sending a bit? (Module 0, Section 0.2.)

# %% [markdown]
# ### BEGIN SOLUTION
# (a) The voltage drop across the piece is $V(x) - V(x+\Delta x) = I\,r\Delta x$, so $I = -\frac{1}{r}\frac{V(x+\Delta x)-V(x)}{\Delta x} \to -\frac1r\partial_x V$.
#
# (b) $c\Delta x\,\partial_t V = I(x) - I(x+\Delta x)$, so $c\,\partial_t V = -\partial_x I = \frac1r\partial_x^2 V$.
#
# (c) $r$ is Ω/m and $c$ is F/m, so $rcL^2$ has units Ω·F $=$ s. Cutting the wire into $k$ pieces gives $k$ delays of
# $0.38\,rc(L/k)^2$, a total of $0.38\,rcL^2/k$: $k$ times less wire delay (paid for with the repeaters' own delay and
# capacitance).
#
# (d) No. Module 0 showed that charging a capacitance $C$ to $V_{dd}$ through *any* conductor costs $CV_{dd}^2$ from the
# supply. A distributed resistance is just a more complicated conductor. The resistance decides how fast, not how much.
# ### END SOLUTION

# %% [markdown]
# ## 7.3 A wire with a subthreshold driver
#
# Now drive the wire with a real transistor. To simulate a distributed line, chop it into $n$ segments, each a resistor
# $R_w/n$ followed by a capacitor $C_w/n$ to ground: an **RC ladder**. As $n$ grows the ladder becomes the diffusion
# equation (that is how one solves it numerically). The near end is driven by a PMOS that has just been switched fully
# on, with its source at $V_{dd}$. By Module 1 its current into the wire is
#
# $$ I_{drv} = I_{on}\left(1 - e^{(V_0 - V_{dd})/V_T}\right), $$
#
# with $V_0$ the near-end voltage and $I_{on}$ the on-current, roughly constant until the wire is within a few $V_T$ of
# $V_{dd}$.
#
# Measure voltages in $V_T$, time in units of $R_wC_w$, and currents in units of $V_T/R_w$. Then the only parameters
# are $U_{dd}$ and the dimensionless driver strength
#
# $$ g = \frac{I_{on}R_w}{V_T}, $$
#
# the voltage the driver's full current would drop across the whole wire, in $V_T$. Large $g$ means a strong driver on a
# resistive wire; small $g$ means a weak driver.
#
# **Problem 7.2 [code + pen].** Write `rc_line_far_end(g, Udd, n_segments, s)`, returning the far-end voltage (in $V_T$)
# at the dimensionless times `s`, starting from a wire at 0 V. Node $j = 0, \dots, n-1$ has capacitance $1/n$; neighbouring
# nodes are joined by resistance $1/n$; the driver feeds node 0 and the far end is node $n-1$. Each node obeys
# "capacitance × $dU/ds$ = current in − current out". Use `solve_ivp` with `method="LSODA"` (the ladder is stiff).
#
# The cell then measures the far-end 50% delay for driver strengths from very weak to very strong and compares it with
# the two limits:
#
# * **lumped**: a weak driver, so the whole wire charges together, like Module 5, at $t \approx C_wV_{dd}/(2I_{on})$, i.e.
#   $s \approx U_{dd}/(2g)$;
# * **distributed**: a strong driver, so the delay is the wire's own, $s \approx 0.38$.
#
# Then answer: (a) roughly at what $g$ do the two limits cross? (b) Write the crossover as a condition on $I_{on}$:
# show the wire's resistance matters once $I_{on} \gtrsim V_{dd}/(0.76\,R_w)$.

# %%
def rc_line_far_end(g, Udd, n_segments, s):
    """Far-end voltage [V_T] of an RC ladder (total R_w = C_w = 1) driven by a subthreshold PMOS of strength g."""
    ### BEGIN SOLUTION
    n = n_segments

    def rhs(t, v):
        i_res = n * (v[:-1] - v[1:])                     # current from node j to node j+1 (resistance 1/n)
        i_drv = g * (1 - np.exp(v[0] - Udd))
        dv = np.empty_like(v)
        dv[0] = i_drv - i_res[0]
        dv[1:-1] = i_res[:-1] - i_res[1:]
        dv[-1] = i_res[-1]
        return n * dv                                    # divide by the node capacitance 1/n

    sol = solve_ivp(rhs, (0, s[-1]), np.zeros(n), t_eval=s, method="LSODA", rtol=1e-8, atol=1e-10)
    return sol.y[-1]
    ### END SOLUTION


def far_end_delay(g, Udd, n_segments=60):
    s = np.linspace(0, 3.0 + 2 * Udd / g, 4000)
    return pt.crossing_time(s, rc_line_far_end(g, Udd, n_segments, s), Udd / 2, rising=True)


Udd = 6.0
gs = np.logspace(-1, 3, 13)
t50 = np.array([far_end_delay(g, Udd) for g in gs])
pt.check("weak driver: lumped limit", t50[0], Udd / (2 * gs[0]), rtol=0.03)
pt.check("strong driver: 0.38 R_w C_w", t50[-1], 0.38, rtol=0.03)
pt.check("ladder converged to 1% (n = 30 vs 60)", far_end_delay(10.0, Udd, 30), far_end_delay(10.0, Udd, 60), rtol=1e-2)

plt.loglog(gs, t50, "ko", label="RC ladder simulation")
plt.loglog(gs, Udd / (2 * gs), "C0--", label=r"lumped: $U_{dd}/(2g)$")
plt.axhline(0.38, color="C3", ls="--", label=r"distributed: $0.38$")
plt.loglog(gs, Udd / (2 * gs) + 0.38, "C2:", lw=2, label="sum (rough interpolation)")
plt.xlabel(r"driver strength $g = I_{on}R_w/V_T$"); plt.ylabel(r"far-end delay [$R_wC_w$]"); plt.legend(); plt.show()

# %% [markdown]
# ### BEGIN SOLUTION
# (a) $U_{dd}/(2g) = 0.38$ at $g \approx U_{dd}/0.76 \approx 8$ for $U_{dd} = 6$. Well below that the driver sets the delay and
# the wire is effectively one lumped capacitor; well above, the wire's own diffusion time does. The simple sum of the
# two is a fair guide in between (to tens of percent).
#
# (b) $g \gtrsim U_{dd}/0.76$ means $I_{on}R_w/V_T \gtrsim V_{dd}/(0.76\,V_T)$, i.e. $I_{on} \gtrsim V_{dd}/(0.76\,R_w)$. The $C_w$ cancels:
# the comparison is between the driver's "effective resistance" $V_{dd}/I_{on}$ and the wire's resistance.
# ### END SOLUTION

# %% [markdown]
# ## 7.4 Which model applies?
#
# **Problem 7.3 [pen].** The criterion $I_{on} \gtrsim V_{dd}/(0.76\,R_w)$ from Problem 7.2 involves both the wire and the
# transistor, and both vary enormously.
#
# * Wire resistance per length ranges from roughly $0.01$–$0.1$ Ω/µm for thick upper metal layers to tens of Ω/µm for
#   the thinnest local wires in recent processes.
# * A subthreshold transistor's on-current goes like $(W/L)\,e^{(V_{dd} - V_{th})/(nV_T)}$. It can be anywhere from nA to
#   tens of µA, depending on its threshold voltage, its width, and $V_{dd}$.
#
# (These are order-of-magnitude figures; look up the process you are modelling.)
#
# (a) For a 1 mm wire at $V_{dd} = 150$ mV, find the crossover $I_{on}$ for $r = 0.05$ Ω/µm and for $r = 20$ Ω/µm.
#
# (b) For each case, is a subthreshold driver likely to be in the lumped or the distributed regime? Which knobs (threshold
# voltage, transistor width, $V_{dd}$, metal layer, wire length) move a design from one regime to the other, and how
# strongly?
#
# (c) In the lumped regime, does cutting the wire into $k$ repeated segments make it faster? (Think about what sets the
# delay there, and remember Module 5's chain factor.) In the distributed regime?

# %% [markdown]
# ### BEGIN SOLUTION
# (a) $I_{on}^* = V_{dd}/(0.76\,rL)$. Thick metal: $R_w = 50$ Ω, $I_{on}^* \approx 0.15/38 \approx 4$ mA. Thin local metal:
# $R_w = 20$ kΩ, $I_{on}^* \approx 0.15/(1.5\times10^4) \approx 10$ µA.
#
# (b) On thick metal, no subthreshold transistor comes close to mA, so the wire is a lumped capacitor and only $C_w$
# matters. On thin metal the crossover is ~10 µA, which a wide, low-$V_{th}$ device can reach, so either regime is
# possible. The threshold voltage and $V_{dd}$ act *exponentially* through $I_{on}$ (a factor of $e$ per $V_T$); the width
# linearly; the wire length linearly through $R_w$ (and the wire delay itself goes like $L^2$).
#
# (c) Lumped: the delay is (total capacitance)×$V_{dd}/I_{on}$, which doesn't drop when you split the wire; repeaters add
# their own gate capacitance and, by Module 5, each stage waits for the previous one's full swing. Distributed: the
# $0.38\,R_wC_w$ part falls like $1/k$, so repeaters help until the per-stage driver delay dominates.
# ### END SOLUTION

# %% [markdown]
# ## 7.5 Beyond RC: transmission lines
#
# A wire also has inductance $\ell$ per unit length. Including it turns the diffusion equation into the *telegrapher's
# equations*, whose solutions are waves travelling at speed $1/\sqrt{\ell c}$, a sizeable fraction of the speed of light,
# so of order 10 ps per mm. Inductance matters when signal edges are about as fast as that time of flight, as in fast
# off-chip links and long, wide on-chip clock and power wires at GHz speeds. Subthreshold edges take nanoseconds or
# longer, so the RC models above are the right starting point. Any textbook on digital integrated circuits covers all
# three models (for example Rabaey, Chandrakasan and Nikolić, *Digital Integrated Circuits*, the chapter on wires).

# %% [markdown]
# ## 7.6 The research questions
#
# **Problem 7.4 [open].** None of these has a known answer. Pick one to start with.
#
# 1. **The interconnect version of [RU] Eq. 4.** For a link of length $L$ and error budget $p$, what are the optimal $V_{dd}$,
#    driver sizing, and number of stages, and what is $E^*/E_{ref}$? What plays the role of $\ell$ and $\rho$ in Module 6's toy model?
# 2. **Which wire model, for which devices?** Problem 7.3 shows that the answer depends on the metal layer and on the
#    driver's $V_{th}$ and size. Map out the regimes for realistic processes. When the wire's resistance matters, the
#    simulations need a resistive element, which `project_ekv` doesn't have yet; a ladder solver like Problem 7.2's is
#    one way in.
# 3. **Sizing versus repeating.** A link's delay is a sum of stage delays, so by Module 5 its relative margin shrinks like
#    $1/\sqrt k$ with the number of stages. But by Pelgrom's law (Module 2) a single driver $m$ times wider has its own
#    $\sigma$ reduced by $\sqrt m$. Which buys reliability more cheaply, including the tapered buffers needed to get from a
#    minimum-size gate to a large driver?
# 4. **Static failure of links.** Module 4 (Section 4.5) showed one bad repeater is usually masked. Measure the link
#    failure probability against $P_g$. Is there a cluster law like [SD] Eq. 3?
# 5. **What is different from logic?** Activity factors on buses, long idle periods (leakage with no useful work), coupling
#    capacitance between neighbouring wires (crosstalk is a correlated error source), and the receiver at the far end.
# 6. **Beyond inverters.** Low-swing and differential signalling are the standard tricks for cheap interconnect at 1 V.
#    What do they look like when the swing is already a few $V_T$?

# %% [markdown]
# ## Summary
#
# * A wire is a distributed RC line, and its voltage obeys a diffusion equation. Its own delay is a diffusion time,
#   $\approx 0.38\,R_wC_w \propto L^2$, which is why repeaters help when the wire's resistance dominates.
# * A current-limited subthreshold driver takes $\approx C_wV_{dd}/(2I_{on})$. The wire's resistance matters once
#   $I_{on} \gtrsim V_{dd}/(0.76\,R_w)$, which depends on the metal layer and, exponentially, on the driver's $V_{th}$.
# * Either way the energy per transition is $C_wV_{dd}^2$: resistance decides how fast, not how much.
# * Inductance (transmission lines) matters only for edges as fast as the time of flight, far from subthreshold speeds.
#
# **Reading now:** the [RU] main-text paragraph on interconnect; [SD] main text for the cluster law; a textbook chapter on
# wires (for example Rabaey, Chandrakasan and Nikolić, *Digital Integrated Circuits*).
