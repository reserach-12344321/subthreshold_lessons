# %% [markdown]
# # Module 3 — The CMOS inverter: from two currents to a logic gate
#
# **Goals.** By the end of this module you should be able to
#
# 1. write down the differential equation that governs a CMOS inverter, in terms of voltages and in the
#    exponentiated variables $x, y, d$;
# 2. solve it numerically yourself, and with `project_ekv`;
# 3. derive the inverter's static transfer curve $V_{out}(V_{in})$ in closed form, and its gain;
# 4. explain *signal restoration* with a picture: why a chain of inverters cleans up a sloppy input, and what has to go wrong for it not to.
#
# **You need** Modules 1–2: the subthreshold I–V curves of the NMOS and PMOS, and the notation $U = V/V_T$.
#
# > **In the papers.** Everything in this module is a slow, worked version of two short passages:
# > [RU] SM Sec. C.1 (the inverter's equation of motion, Eq. C4) and [SD] SM Sec. B.1 (the static transfer curve, Eq. B3).
# > Read them *after* this module; they should then look like summaries of things you have already done.

# %%
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent))   # makes pset_tools importable
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import project_ekv as ekv
from project_ekv import Parameter as P
import pset_tools as pt
plt.style.use("default")   # white backgrounds, even in dark-themed editors like PyCharm
pt.setup_plots()          # a few readability tweaks on top

# %% [markdown]
# ## 3.1 The circuit
#
# The inverter is one PMOS stacked on one NMOS. Both gates are tied to the input. The PMOS connects the output to the
# supply $V_{dd}$; the NMOS connects it to ground. The output node has some capacitance $C$ to ground: the gates
# of whatever it drives, plus the wire.

# %%
pt.draw_inverter()

# %% [markdown]
# Intuition first. If $V_{in}=0$ the NMOS is off (its gate is at its source voltage) and the PMOS is fully on
# (its gate is $V_{dd}$ below its source), so the output is pulled up to $V_{dd}$. If $V_{in}=V_{dd}$ the roles swap.
# In between, both transistors conduct, and the output sits wherever the two currents balance.
#
# Charge conservation at the output node (Kirchhoff's current law) says the capacitor's charge changes by whatever
# the PMOS pushes in minus whatever the NMOS pulls out:
#
# $$ C\,\frac{dV_{out}}{dt} = I_p - I_n . $$
#
# **Problem 3.1 [pen].** Using the subthreshold I–V curves from Module 1 (with $n=1$, sources and bodies tied),
# write $I_p$ and $I_n$ in terms of $U_{in}, U_{out}, U_{dd}$ and the strengths $I_p, I_n$ (we overload the
# symbols: $I_{n/p}$ is the transistor's *strength*, the prefactor of its I–V curve). Then write the ODE.

# %% [markdown]
# ### BEGIN SOLUTION
# The PMOS has its source at $V_{dd}$, gate at $V_{in}$, drain at $V_{out}$:
# $\;I_p\,e^{U_{dd}-U_{in}}\left(1-e^{U_{out}-U_{dd}}\right)$.
# The NMOS has its source at ground, gate at $V_{in}$, drain at $V_{out}$:
# $\;I_n\,e^{U_{in}}\left(1-e^{-U_{out}}\right)$. So
#
# $$ C V_T\,\frac{dU_{out}}{dt} = I_p\,e^{U_{dd}-U_{in}}\left(1-e^{U_{out}-U_{dd}}\right) - I_n\,e^{U_{in}}\left(1-e^{-U_{out}}\right). $$
# ### END SOLUTION

# %% [markdown]
# ## 3.2 Going exponential
#
# The voltages enter the ODE of Problem 3.1 only through exponentials. As in Module 1 (Problem 1.2), switch to the
# exponentiated voltages
#
# $$ x = e^{U_{in}},\qquad y = e^{U_{out}},\qquad d = e^{U_{dd}}, $$
#
# which turn those exponentials into polynomials. Logic 0 is $y \approx 1$ and logic 1 is $y \approx d$. Following the
# papers, also write the strengths in units of $I_0$, $\alpha_{n/p} = I_{n/p}/I_0$, as in Module 0's dimensionless
# currents.
#
# One more change, to the clock. Measure time in units of
#
# $$ \frac{C V_T}{I_0\, e^{U_{dd}}}, \qquad\text{i.e.}\qquad \tau = t\,\frac{d\,I_0}{C V_T}. $$
#
# This is the time it takes a fully-on transistor (gate drive $V_{dd}$, so current $\sim I_0 e^{U_{dd}}$) to move the
# charge $C V_T$. It is the natural "tick" of a subthreshold gate, and it gets **exponentially** shorter as $V_{dd}$
# goes up. Measuring time in ticks takes that exponential out of the dynamics, so what's left shows how the inverter
# behaves at any supply.
#
# **Problem 3.2 [pen].** Show that the ODE of Problem 3.1 becomes
#
# $$ \frac{dy}{d\tau} = \frac{\alpha_p}{x}\left(y-\frac{y^2}{d}\right) - \frac{\alpha_n x}{d}\,(y-1). \tag{3.1}$$
#
# *Hint:* $dy/dt = y\,dU_{out}/dt$. This is [RU] Eq. C4, the starting point for everything in Modules 4–6.

# %% [markdown]
# ### BEGIN SOLUTION
# Multiply the Problem 3.1 ODE by $y/(C V_T)$ and use $dy/dt = y\,dU_{out}/dt$:
#
# $$ \frac{dy}{dt} = \frac{1}{CV_T}\left[I_p\frac{d}{x}\left(y-\frac{y^2}{d}\right) - I_n x\,(y-1)\right]. $$
#
# Now $dt = d\tau\, C V_T/(d I_0)$, so dividing through by $d I_0$ gives Eq. 3.1.
# ### END SOLUTION

# %% [markdown]
# **Problem 3.3 [code].** Solve Eq. 3.1 yourself with `scipy.integrate.solve_ivp` for a balanced inverter
# ($\alpha_n=\alpha_p=1$) at $U_{dd}=4$ ($\approx 100$ mV at room temperature), whose input has just switched low
# ($x=1$) while the output starts at logic 0 ($y=1$). Integrate to $\tau = 12$ and plot $U_{out}(\tau)/U_{dd}$.
#
# Fill in `rhs` and `solve_inverter`; the check compares your waveform to `project_ekv`.

# %%
def rhs(tau, y, x, d, alpha_n, alpha_p):
    """Right-hand side of Eq. 3.1."""
    ### BEGIN SOLUTION
    return alpha_p / x * (y - y**2 / d) - alpha_n * x / d * (y - 1)
    ### END SOLUTION


def solve_inverter(Uin, Udd, alpha_n, alpha_p, Uout0, taus):
    """Return U_out at the times `taus` (in ticks, tau)."""
    ### BEGIN SOLUTION
    x, d = np.exp(Uin), np.exp(Udd)
    sol = solve_ivp(rhs, (taus[0], taus[-1]), [np.exp(Uout0)], t_eval=taus,
                    args=(x, d, alpha_n, alpha_p), rtol=1e-10, atol=1e-12, method="LSODA")
    return np.log(sol.y[0])
    ### END SOLUTION


Udd = 4.0
taus = np.linspace(0, 12, 400)
U_mine = solve_inverter(0.0, Udd, 1.0, 1.0, 0.0, taus)

# the same experiment in project_ekv (C = I_0 = V_T = 1, so tau = t * d)
ts, U_ekv = pt.step_response(Udd, alpha_n=1.0, alpha_p=1.0, rising_output=True, t_end=12 / np.exp(Udd), n_times=400)
plt.plot(taus, U_mine / Udd, lw=3, alpha=0.5, label="my solve_ivp")
plt.plot(ts * np.exp(Udd), U_ekv / Udd, "k--", label="project_ekv")
plt.xlabel(r"$\tau$"); plt.ylabel(r"$V_{out}/V_{dd}$"); plt.legend(); plt.show()
pt.check("waveform matches project_ekv", U_mine, U_ekv, rtol=1e-4, atol=1e-6)

# %% [markdown]
# That's it: `project_ekv` integrates exactly this kind of equation, for circuits with thousands of nodes and
# batches of thousands of random parameter draws, in C++. From now on you can trust it the way you'd trust a
# lab instrument you've calibrated.
#
# **Problem 3.4 [code].** Build the same inverter in `project_ekv` yourself (see Sec. 1–2 of
# `project_ekv/examples/tutorial.ipynb`). Write `ekv_inverter_waveform`, which simulates one inverter with load $C = 1$,
# its input held at `Uin` and its output starting at `Uout0`, and returns $U_{out}$ at the save times `ts` (in the
# simulator's time unit $C_0 V_T/I_0$). The check compares it with `pt.step_response` from the cell above, which ran
# the same experiment. After this problem we will use the builders
# in `pset_tools` (`pt.Inverter`, `pt.InverterChain`, `pt.step_response`, `pt.measure_vtc`), which are
# the same thing with batching conveniences.

# %%
def ekv_inverter_waveform(Uin, Udd, alpha_n, alpha_p, Uout0, ts):
    """Simulate one inverter (load C = 1) in project_ekv; return U_out at the save times ts (units C_0 V_T / I_0)."""
    ### BEGIN SOLUTION
    vdd, gnd, inp, out = (ekv.Node(s) for s in ("vdd", "gnd", "in", "out"))
    s_vdd, s_gnd, s_in = (ekv.VoltageSource([n]) for n in (vdd, gnd, inp))
    circuit = [
        ekv.PMOS(vdd, out, inp, vdd, scale=P(alpha_p)),     # source, drain, gate, body
        ekv.NMOS(gnd, out, inp, gnd, scale=P(alpha_n)),
        ekv.Capacitor([out, gnd], P(1.0)),
        s_vdd, s_gnd, s_in,
    ]
    cc = ekv.CompiledCircuit(circuit)
    sources = {s_vdd: P(Udd), s_gnd: P(0.0), s_in: P(Uin)}
    q0 = ekv.voltages_to_charges(cc, sources, {out: P(Uout0)})
    save = ekv.VoltageSaveGroup(ts, [out])
    res = ekv.simulate(cc, q0, ekv.InputSchedule([0.0, ts[-1]], sources), [save], ekv.SolverSpec())
    return res[save][:, 0]
    ### END SOLUTION


U_built = ekv_inverter_waveform(0.0, Udd, 1.0, 1.0, 0.0, ts)
pt.check("my project_ekv inverter", U_built, U_ekv, rtol=1e-4, atol=1e-6)

# %% [markdown]
# ## 3.3 The static transfer curve
#
# Hold the input fixed and wait. The output settles where $dy/d\tau = 0$. The curve of settled output against
# input, $V_{out} = g(V_{in})$, is the **voltage transfer curve** (VTC). It is the single most important picture of a
# logic gate.
#
# **Problem 3.5 [pen].** Set Eq. 3.1 to zero and show that the steady state solves the quadratic
#
# $$ y^2 - \left(d - \alpha x^2\right) y - \alpha x^2 = 0, \qquad \alpha = \frac{\alpha_n}{\alpha_p}. \tag{3.2}$$
#
# Which root is physical? Notice that only the **ratio** $\alpha$ of the two strengths matters for the static
# behaviour. (This is [SD] Eq. B3; the paper writes it as $0 = d\,y(1-y/d) - \alpha x^2 (y-1)$.)

# %% [markdown]
# ### BEGIN SOLUTION
# Setting Eq. 3.1 to zero and multiplying by $x d/\alpha_p$: $\;d\,y - y^2 - \alpha x^2 (y-1) = 0$, i.e.
# $y^2 - (d-\alpha x^2)y - \alpha x^2 = 0$. The product of the roots is $-\alpha x^2 < 0$, so exactly one root is
# positive, and $y = e^{U_{out}} > 0$ forces
#
# $$ y = \tfrac12\left[(d-\alpha x^2) + \sqrt{(d-\alpha x^2)^2 + 4\alpha x^2}\right]. $$
# ### END SOLUTION

# %% [markdown]
# **Problem 3.6 [code].** Implement the VTC as `vtc(Uin, Udd, alpha)`, returning the settled $U_{out}$ (Eq. 3.2 solved
# for $y$, then $U_{out} = \ln y$). The check compares it to the simulator holding the input at each value and
# waiting (`pt.measure_vtc`). The cell then plots $V_{out}/V_{dd}$ against $V_{in}/V_{dd}$ for a balanced inverter at
# $U_{dd} = 1, 2, 4, 8$.

# %%
def vtc(Uin, Udd, alpha):
    """Settled U_out for input U_in, supply U_dd and strength ratio alpha = alpha_n / alpha_p."""
    ### BEGIN SOLUTION
    x2, d = np.exp(2 * np.asarray(Uin, float)), np.exp(Udd)
    b = d - alpha * x2
    return np.log((b + np.sqrt(b**2 + 4 * alpha * x2)) / 2)
    ### END SOLUTION


Uin = np.linspace(0, 4, 41)
pt.check("VTC, balanced, U_dd = 4", vtc(Uin, 4.0, 1.0), pt.measure_vtc(Uin, 4.0, 1.0, 1.0), rtol=1e-6)
pt.check("VTC, alpha = 5, U_dd = 4", vtc(Uin, 4.0, 5.0), pt.measure_vtc(Uin, 4.0, 5.0, 1.0), rtol=1e-6)

s = np.linspace(0, 1, 401)
for U in [1, 2, 4, 8]:
    plt.plot(s, vtc(s * U, U, 1.0) / U, label=f"$U_{{dd}}={U}$")
plt.plot(s, s, color="gray", lw=0.8, ls=":")
plt.xlabel(r"$V_{in}/V_{dd}$"); plt.ylabel(r"$V_{out}/V_{dd}$"); plt.legend(); plt.show()

# %% [markdown]
# **Problem 3.7 [pen].** Look at your plot. At low $U_{dd}$ the VTC is a lazy slope; as $U_{dd}$ grows it becomes a
# step. Make this quantitative: for $\alpha=1$, show that the VTC passes through $(V_{dd}/2, V_{dd}/2)$ and that its
# slope there is
#
# $$ \left.\frac{dV_{out}}{dV_{in}}\right|_{V_{dd}/2} = -\left(e^{U_{dd}/2}-1\right). $$
#
# *Hint:* differentiate Eq. 3.2 with respect to $x$, remembering that $y$ depends on $x$ along the curve, and solve for
# $dy/dx$. Then use the chain rule: $dU_{out}/dU_{in} = (x/y)\,dy/dx$, since $U = \ln x$.
#
# A gate whose gain magnitude is below 1 *shrinks* every signal it passes on; a long chain of them would wash
# any input out to the midpoint. What is the smallest $V_{dd}$ (in mV at 300 K) for which a balanced inverter has
# $|{\rm gain}| > 1$? (This is the classic $2\ln 2\, V_T$ limit; see Meindl & Davis, *IEEE JSSC* **35**, 1515 (2000).)

# %% [markdown]
# ### BEGIN SOLUTION
# Differentiating Eq. 3.2 with respect to $x$: $2y\,y' - (d-\alpha x^2)\,y' + 2\alpha x\,y - 2\alpha x = 0$, so
# $y' = 2\alpha x(1-y)/(2y-d+\alpha x^2)$. At $\alpha=1$, $x=\sqrt d$, Eq. 3.2 becomes $y^2 - d = 0$, so $y=\sqrt d$: the curve
# passes through the midpoint. There, with $dU_{out}/dU_{in} = (x/y)\,y'$,
#
# $$ \frac{dU_{out}}{dU_{in}} = -\frac{x\cdot 2x(y-1)}{y(2y-d+x^2)} = -\frac{2d(\sqrt d-1)}{\sqrt d\cdot 2\sqrt d} = -(\sqrt d - 1). $$
#
# $|{\rm gain}|>1 \iff \sqrt d > 2 \iff U_{dd} > 2\ln 2 \approx 1.386$, i.e. $V_{dd} > 35.8$ mV at 300 K.
# ### END SOLUTION

# %%
def gain_mid_numeric(Udd, h=1e-6):
    return (vtc(Udd / 2 + h, Udd, 1.0) - vtc(Udd / 2 - h, Udd, 1.0)) / (2 * h)

def gain_mid_formula(Udd):
    ### BEGIN SOLUTION
    return -(np.exp(Udd / 2) - 1)
    ### END SOLUTION

Us = np.array([1.0, 2.0, 4.0, 8.0])
pt.check("midpoint gain", gain_mid_formula(Us), [gain_mid_numeric(U) for U in Us], rtol=1e-5)
print(f"V_T at 300 K = {1e3 * pt.thermal_voltage(300):.2f} mV")

# %% [markdown]
# ## 3.4 Imbalance moves the switching point
#
# Real transistors are never perfectly balanced: manufacturing variation (Module 2) makes $\alpha$ random, and
# $\ln\alpha$ has a standard deviation of order 1 in modern processes. What does imbalance do to the VTC?
#
# **Problem 3.8 [pen].** Show that, for any $\alpha$, the output is exactly at $V_{dd}/2$ when
#
# $$ U_{in} = \frac{U_{dd}}{2} - \frac12\ln\alpha . $$
#
# So a strong NMOS ($\alpha>1$) drags the switching point toward ground by half of $\ln\alpha$, in units of $V_T$.
# Roughly how large does $|\ln\alpha|$ have to be before the switching point is pushed all the way to a rail? Keep
# your answer; Module 4 makes it precise.

# %% [markdown]
# ### BEGIN SOLUTION
# Put $y=\sqrt d$ in Eq. 3.2: $d - (d-\alpha x^2)\sqrt d - \alpha x^2 = d(1-\sqrt d) + \alpha x^2(\sqrt d - 1)
# = (\sqrt d - 1)(\alpha x^2 - d) = 0$, so $\alpha x^2 = d$,
# i.e. $U_{in} = U_{dd}/2 - \tfrac12\ln\alpha$. The switching point reaches a rail when $\tfrac12|\ln\alpha| \approx U_{dd}/2$,
# i.e. $|\ln\alpha| \approx U_{dd}$. (Module 4: the gate actually fails a bit earlier, at $|\ln\alpha| \approx U_{dd} - \ln(27/4)$.)
# ### END SOLUTION

# %%
Udd = 4.0
alphas = np.array([1 / 20, 1 / 4, 1.0, 4.0, 20.0])
s = np.linspace(0, 1, 401)
for a in alphas:
    plt.plot(s, vtc(s * Udd, Udd, a) / Udd, label=fr"$\ln\alpha = {np.log(a):+.1f}$")
    plt.axvline(0.5 - 0.5 * np.log(a) / Udd, color=plt.gca().lines[-1].get_color(), lw=0.8, ls=":")
plt.xlabel(r"$V_{in}/V_{dd}$"); plt.ylabel(r"$V_{out}/V_{dd}$"); plt.title(r"$U_{dd}=4$"); plt.legend(); plt.show()

# %% [markdown]
# ## 3.5 Restoration: why a chain of inverters cleans up a signal
#
# Digital logic works because gates **regenerate**: a logic 0 that has drooped up to $0.3\,V_{dd}$ on the way in comes
# out as a cleaner logic 1, and after a few gates it is indistinguishable from a perfect one. Let's see it.

# %%
pt.draw_chain(4)

# %% [markdown]
# **Problem 3.9 [code].** Feed a chain of inverters a sloppy logic 0 and predict where every node settles.
#
# Write `chain_voltages(V0, Udd, n_stages, alpha)`. It takes the chain's input voltage $V_0$ and returns a NumPy array
# $[V_0, V_1, \dots, V_{n}]$ (length `n_stages + 1`) of the settled node voltages, all in units of $V_T$, using your
# `vtc`. *Hint:* a gate draws no current, so stage $k+1$ doesn't load stage $k$. Each stage's output is therefore just
# the VTC of its input.
#
# The cell then runs it for 8 balanced inverters at $U_{dd}=4$ with $V_0 = 0.35\,V_{dd}$ and checks your voltages
# against `pt.InverterChain`, which simulates the whole chain. It also plots the **droop** of each node from its
# ideal rail ($V_k$ for a logic 0, $V_{dd}-V_k$ for a logic 1) against $k$, on a log scale.

# %%
def chain_voltages(V0, Udd, n_stages, alpha=1.0):
    """Settled voltages [V_0, V_1, ..., V_n] of a chain of identical inverters with input V_0 (all in V_T)."""
    ### BEGIN SOLUTION
    V = [V0]
    for k in range(n_stages):
        V.append(vtc(V[-1], Udd, alpha))
    return np.array(V)
    ### END SOLUTION


Udd, n_stages, V0 = 4.0, 8, 0.35 * 4.0
V = chain_voltages(V0, Udd, n_stages)

chain = pt.InverterChain(n_stages, alpha_n=1.0, alpha_p=1.0)
q = chain.settled_charges(Udd, V0)
V_sim = np.concatenate([[V0], ekv.charges_to_voltages(chain.compiled, chain.sources(Udd, V0), q)])
pt.check("chain voltages", V, V_sim, rtol=1e-5, atol=1e-8)

logic_one = np.arange(n_stages + 1) % 2 == 1          # V_0 is a 0, V_1 a 1, ...
droop = np.where(logic_one, Udd - V, V)
plt.semilogy(droop, "o-")
plt.xlabel("stage $k$"); plt.ylabel(r"droop [$V_T$]"); plt.show()

# %% [markdown]
# The droop collapses within two or three stages and then stops at a floor. **Why is there a floor?** (Think about
# which transistor is still conducting a little when the output is "fully" high.)
#
# ### The picture behind restoration
#
# For a balanced inverter, $g(V_{dd}-v) = V_{dd} - g(v)$, so every stage applies the same map to the droop:
#
# $$ \delta_{k+1} = h(\delta_k), \qquad h(\delta) = V_{dd} - g(\delta). $$
#
# A droop shrinks when $h(\delta) < \delta$, i.e. when the VTC lies **above** the line
#
# $$ \Pi:\quad V_{out} = V_{dd} - V_{in}. $$
#
# The fixed points of the droop map are where $g$ crosses $\Pi$. The plot below draws both, plus the cobweb of
# the chain you just simulated. This line $\Pi$ is exactly the "red surface" of [SD] Fig. 3 and SM Fig. S2,
# specialized to a one-input gate.

# %%
Udd = 4.0
v = np.linspace(0, Udd, 400)
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(v, vtc(v, Udd, 1.0), label="VTC $g$")
ax.plot(v, Udd - v, color="C3", label=r"$\Pi$: $V_{out}=V_{dd}-V_{in}$")
d_k = droop[0]
for k in range(5):                                   # cobweb on the droop map
    d_next = Udd - vtc(d_k, Udd, 1.0)
    ax.plot([d_k, d_k], [Udd - d_k, vtc(d_k, Udd, 1.0)], "k", lw=0.8)
    ax.plot([d_k, d_next], [vtc(d_k, Udd, 1.0), Udd - d_next], "k", lw=0.8)
    d_k = d_next
ax.set_xlabel(r"$V_{in}$ [$V_T$]"); ax.set_ylabel(r"$V_{out}$ [$V_T$]"); ax.legend(); ax.set_aspect("equal"); plt.show()

# %% [markdown]
# **Problem 3.10 [pen].** In the plot, $g$ crosses $\Pi$ three times. Classify each crossing as a stable or unstable
# fixed point of the droop map, and say in words what each one means for a long chain. What does the middle one
# have to do with the gain you computed in Problem 3.7?

# %% [markdown]
# ### BEGIN SOLUTION
# The two outer crossings $D_0$ (near $V_{in}=0$) and $D_1$ (near $V_{in}=V_{dd}$) are stable: droops near them are pulled
# in, which is why the chain's droop decays to a floor (the floor *is* the location of $D_0$/$D_1$). The middle crossing at
# $V_{dd}/2$ is unstable: a droop slightly below it shrinks toward $D_0$, slightly above it grows toward the other logic
# value. Its instability is exactly the condition $|g'(V_{dd}/2)| > 1$, i.e. $|{\rm gain}|>1$ from Problem 3.7, since the
# slope of $h$ there is $-g'$. At $U_{dd} < 2\ln 2$ the three crossings merge into one and nothing is restored.
# ### END SOLUTION

# %% [markdown]
# **Problem 3.11 [explore].** Drag the sliders (run this notebook live). For a fixed $U_{dd}$, how far can you push
# $\ln\alpha$ before one of the outer crossings disappears? Which one disappears for $\alpha > 1$, and what does that
# mean for a logic 1 passing through this gate? How does the critical $\ln\alpha$ scale with $U_{dd}$? Write down a
# guess; Module 4 derives it.

# %%
try:
    from ipywidgets import interact, FloatSlider

    @interact(Udd=FloatSlider(value=4.0, min=1.0, max=8.0, step=0.1, description="U_dd"),
              log_alpha=FloatSlider(value=0.0, min=-8.0, max=8.0, step=0.1, description="ln α"))
    def explore(Udd, log_alpha):
        v = np.linspace(0, Udd, 600)
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.plot(v / Udd, vtc(v, Udd, np.exp(log_alpha)) / Udd, label="VTC")
        ax.plot(v / Udd, 1 - v / Udd, color="C3", label=r"$\Pi$")
        ax.set_xlabel(r"$V_{in}/V_{dd}$"); ax.set_ylabel(r"$V_{out}/V_{dd}$"); ax.legend(); ax.set_aspect("equal")
        plt.show()
except ImportError:
    print("ipywidgets not installed; skip this one or vary Udd and log_alpha by hand.")

# %%
# static snapshots of the same exploration (sliders don't show up in a saved notebook)
Udd = 4.0
v = np.linspace(0, Udd, 600)
fig, axs = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
for ax, la in zip(axs, [0.0, 1.5, 2.1, 3.0]):
    ax.plot(v / Udd, vtc(v, Udd, np.exp(la)) / Udd)
    ax.plot(v / Udd, 1 - v / Udd, color="C3")
    ax.set_title(fr"$\ln\alpha = {la}$"); ax.set_xlabel(r"$V_{in}/V_{dd}$"); ax.set_aspect("equal")
axs[0].set_ylabel(r"$V_{out}/V_{dd}$")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## Summary
#
# * The inverter is a one-dimensional ODE, Eq. 3.1. In exponentiated variables only $x$, $d$, $\alpha_n$ and $\alpha_p$ appear;
#   time is measured in ticks of $C V_T / (I_0 e^{U_{dd}})$, which shrink exponentially with $V_{dd}$.
# * Its steady state solves a quadratic (Eq. 3.2) that depends only on the ratio $\alpha=\alpha_n/\alpha_p$.
# * A balanced inverter has midpoint gain $-(e^{U_{dd}/2}-1)$, so it restores signals for $V_{dd} > 2\ln 2\,V_T$.
# * Restoration is a fixed-point picture: the VTC must cross the line $\Pi$ near both rails.
#   Imbalance shifts the VTC sideways by $\tfrac12\ln\alpha$; too much imbalance destroys a crossing. **Module 4**
#   computes how much is "too much", and how likely that is for a randomly manufactured inverter.
#
# **Reading now:** [RU] SM Sec. C.1 up to Eq. C6; [SD] SM Sec. B up to Eq. B5 and Fig. S2.
