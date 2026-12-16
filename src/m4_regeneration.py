# %% [markdown]
# # Module 4 — Regeneration: when does a randomly built inverter stop working?
#
# **Goals.** By the end of this module you should be able to
#
# 1. state the regeneration condition for an inverter as a geometric condition on its transfer curve;
# 2. derive, exactly and to leading order, the critical strength ratio $\alpha_H$ beyond which an inverter fails;
# 3. turn that into a failure probability $P_g$ for a randomly manufactured inverter, and check it with a Monte Carlo
#    experiment in `project_ekv`;
# 4. explain why $P_g$ falls off like $e^{-(\text{energy})}$ and why it is the key input to circuit-level failure rates.
#
# **You need** Module 2 (log-normal strengths, $\Phi$) and Module 3 (Eq. 3.2, the line $\Pi$, the droop map).
#
# > **In the papers.** This module is a worked version of [SD] SM Sec. B.1 (Eqs. B3–B21, Figs. S2–S3). The general
# > regeneration condition for many-input gates is [SD] SM Sec. B (Eqs. B1–B2) and main-text Fig. 3; the circuit-level
# > consequence is [SD] main-text Eq. 3 and Fig. 2.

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
rng = np.random.default_rng(4)


def vtc(Uin, Udd, alpha):
    """Settled U_out of an inverter (Module 3, Eq. 3.2)."""
    x2, d = np.exp(2 * np.asarray(Uin, float)), np.exp(Udd)
    b = d - alpha * x2
    return np.log((b + np.sqrt(b**2 + 4 * alpha * x2)) / 2)

# %% [markdown]
# ## 4.1 The regeneration condition
#
# Recall Module 3. Feed a logic 0 that has drooped up to $V_{in}=\delta$ into an inverter; its output is a logic 1 with
# droop $V_{dd}-g(\delta)$. The droop shrinks when the VTC lies **above** the line $\Pi: V_{out}=V_{dd}-V_{in}$ and grows
# when it lies below. A healthy inverter's VTC crosses $\Pi$ three times:
#
# * $D_0$ near $V_{in}=0$ and $D_1$ near $V_{in}=V_{dd}$: stable. Droops are pulled back to these points.
# * one crossing in between: unstable. It separates "this is a 0" from "this is a 1".
#
# Here they are for a balanced inverter at $U_{dd} = 4$. Filled dots are stable crossings, the open dot is unstable.

# %%
from scipy.optimize import brentq

Udd = 4.0
v = np.linspace(0, Udd, 800)
gap = lambda u, alpha: vtc(u, Udd, alpha) - (Udd - u)      # zero where the VTC crosses Pi
grid = np.linspace(0, Udd, 400)[1:-1]                    # (no grid point lands exactly on a crossing)
brackets = [(a, b) for a, b in zip(grid[:-1], grid[1:]) if np.sign(gap(a, 1.0)) != np.sign(gap(b, 1.0))]
D0, mid, D1 = (brentq(gap, a, b, args=(1.0,)) for a, b in brackets)

fig, ax = plt.subplots(figsize=(5.2, 5.2))
ax.plot(v, vtc(v, Udd, 1.0), label="VTC $g$")
ax.plot(v, Udd - v, color="C3", label=r"$\Pi$: $V_{out} = V_{dd} - V_{in}$")
for u, name, filled in [(D0, "$D_0$", True), (mid, "unstable", False), (D1, "$D_1$", True)]:
    ax.plot(u, Udd - u, "o", ms=9, color="k", mfc="k" if filled else "white", zorder=3)
    ax.annotate(name, (u, Udd - u), xytext=(10, 6), textcoords="offset points", fontsize=12)
ax.add_patch(plt.Rectangle((0, 2.5), 1.5, 1.55, fill=False, ls="--", color="gray"))
ax.annotate("zoomed in below", (0.5, 2.5), xytext=(0.1, 1.3), color="gray", arrowprops=dict(arrowstyle="->", color="gray"))
ax.set_xlabel(r"$V_{in}$ [$V_T$]"); ax.set_ylabel(r"$V_{out}$ [$V_T$]"); ax.set_aspect("equal")
ax.legend(loc="lower left"); plt.show()
print(f"D0 at V_in = {D0:.3f}, unstable crossing at {mid:.3f}, D1 at {D1:.3f}  (V_T units)")

# %% [markdown]
# $D_0$ is where a logic 0 settles: an input slightly off it comes back out of the *next* stage closer to it. The droop
# floor you saw in Module 3's chain is exactly the distance from $D_0$ to the rail.
#
# The **regeneration condition** ([SD] SM Sec. B) says a gate is healthy if, for each logical input, there is a region
# near the rail that it maps back toward the rail: for the inverter, both $D_0$ and $D_1$ must exist.
#
# Now make the inverter unbalanced. As $\ln\alpha$ grows (strong NMOS), the VTC slides left (Problem 3.8). Watch what
# happens to the crossing near $V_{in}=0$, inside the dashed box:

# %%
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, la, title in zip(axs, [1.2, np.log(8.3177), 2.6], ["healthy", "tangent: failure begins", "failed"]):
    ax.plot(v, vtc(v, Udd, np.exp(la)), label="VTC $g$")
    ax.plot(v, Udd - v, color="C3", label=r"$\Pi$")
    ax.set_xlim(0, 1.5); ax.set_ylim(2.5, 4.05)
    ax.set_title(fr"{title}, $\ln\alpha={la:.2f}$"); ax.set_xlabel(r"$V_{in}$ [$V_T$]")
axs[0].set_ylabel(r"$V_{out}$ [$V_T$]"); axs[0].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# As $\alpha$ grows, $D_0$ and the middle crossing approach each other, touch, and
# annihilate. At the moment they touch, $g$ is **tangent** to $\Pi$:
#
# $$ g = \Pi \qquad\text{and}\qquad \frac{\partial g}{\partial U_{in}} = -1 \qquad\text{([SD] Eqs. B6–B7)}. $$
#
# Past that point a logic-0 input with *any* droop produces a logic-1 output with *more* droop. The gate has stopped
# restoring signals in one direction. Call the critical ratio $\alpha_H$. By symmetry (swap NMOS and PMOS) there is a
# matching failure at small $\alpha$, $\alpha_L$, where $D_1$ disappears.
#
# **Problem 4.1 [pen].** Points on $\Pi$ have $V_{out} = V_{dd}-V_{in}$, i.e. $y = d/x$. Substitute this into Eq. 3.2,
# $y^2-(d-\alpha x^2)y-\alpha x^2=0$, and show that the crossings of $g$ with $\Pi$ are the solutions $x\in(1,d)$ of
#
# $$ 0 = x - 1 - \epsilon\,\alpha\, x^3(1-\epsilon x), \qquad \epsilon = 1/d \qquad\text{([SD] Eq. B9)}. $$

# %% [markdown]
# ### BEGIN SOLUTION
# With $y=d/x$: $\frac{d^2}{x^2} - (d-\alpha x^2)\frac{d}{x} - \alpha x^2 = 0$. Multiply by $x^2/d^2$:
# $1 - x + \frac{\alpha x^3}{d} - \frac{\alpha x^4}{d^2} = 0$, i.e. $x - 1 - \epsilon\alpha x^3(1-\epsilon x) = 0$.
# ### END SOLUTION

# %% [markdown]
# ## 4.2 The critical imbalance: two equations, two unknowns
#
# Failure begins when the VTC $g$ just touches $\Pi$: the "tangent" panel of the zoomed figure in Section 4.1. At that
# moment two things are true at once ([SD] Eqs. B6–B7):
#
# 1. **The curves meet.** The VTC passes through a point of $\Pi$. Problem 4.1 already turned this into Eq. B9.
# 2. **They have the same slope there.** $\Pi$ is a straight line of slope $-1$, so the VTC's slope must also be $-1$:
#
#    $$ \frac{dU_{out}}{dU_{in}} = -1 \quad\text{at the tangency point}. $$
#
#    (Measuring both voltages in $V_T$ instead of volts doesn't change a slope.)
#
# Each condition is one equation involving two unknowns: the tangency point $x$ and the imbalance $\alpha$. Two
# equations, two unknowns: together they determine the critical $\alpha_H$, and where on the curve the failure happens.
#
# **Problem 4.2 [pen].**
#
# (a) *The slope of the VTC.* The VTC is given implicitly by Eq. 3.2, $\;y^2 - (d - \alpha x^2)\,y - \alpha x^2 = 0$, with
# $x = e^{U_{in}}$ and $y = e^{U_{out}}$.
#
# 1. Differentiate Eq. 3.2 with respect to $x$, remembering that $y$ depends on $x$ along the curve, and solve for
#    $dy/dx$.
# 2. By the chain rule, $\dfrac{dU_{out}}{dU_{in}} = \dfrac{dU_{out}}{dy}\,\dfrac{dy}{dx}\,\dfrac{dx}{dU_{in}} = \dfrac{x}{y}\,\dfrac{dy}{dx}$.
#    Use this to write the slope condition $dU_{out}/dU_{in} = -1$ as an equation in $x$, $y$, $\alpha$ and $d$, with no
#    derivatives left in it.
#
# (b) At the tangency point the VTC is also on $\Pi$, so $y = d/x$. Substitute, and show that the slope condition becomes
#
# $$ 0 = x - 2 + \epsilon\,\alpha\,x^3(1 - 2\epsilon x), \qquad \epsilon = 1/d \qquad\text{([SD] Eq. B10)}. $$
#
# (c) You now have two equations in two unknowns. They look neater in terms of $a = \epsilon\alpha = \alpha/d$:
#
# $$ x - 1 = a\,x^3\,(1 - \epsilon x) \qquad\text{(B9)}, \tag{4.1}$$
#
# $$ 2 - x = a\,x^3\,(1 - 2\epsilon x) \qquad\text{(B10)}. \tag{4.2}$$
#
# Divide one by the other to eliminate $a$, and show that the tangency point solves the quadratic
# $3x^2 - (2d+4)x + 3d = 0$. Each root, put back into Eq. 4.1, gives a critical $\alpha$.
#
# (d) The smaller root $x_H$ is close to $x = 1$ (input near 0 V): it is the tangency at $D_0$, and its $\alpha$ is
# $\alpha_H$. The larger root is the tangency at $D_1$, with $\alpha_L$. Show that if $(x, \alpha)$ solves Eq. B9, then
# so does $(d/x,\ 1/\alpha)$. (The same holds for B10; check it if you like.) Conclude that $\alpha_L = 1/\alpha_H$
# ([SD] Eq. B11): a strong NMOS and an equally strong PMOS are equally bad.
#
# (e) For which $d$ do the two roots merge? Compare with the minimum supply voltage of Problem 3.7.

# %% [markdown]
# ### BEGIN SOLUTION
# (a) 1. Differentiating: $2y\,y' - (d - \alpha x^2)\,y' + 2\alpha x\,y - 2\alpha x = 0$, so
# $\displaystyle \frac{dy}{dx} = \frac{2\alpha x\,(1 - y)}{2y - d + \alpha x^2}$.
#
# 2. $\dfrac{x}{y}\dfrac{dy}{dx} = -1$ becomes
# $$ 2\alpha x^2 (y-1) = y\,(2y - d + \alpha x^2). $$
#
# (b) With $y = d/x$: the left side is $2\alpha x(d-x)$ and the right side is $d(2d - dx + \alpha x^3)/x^2$. Multiply by
# $x^2/d^2$: $2\epsilon\alpha x^3(1-\epsilon x) = 2 - x + \epsilon\alpha x^3$, i.e. $0 = x - 2 + \epsilon\alpha x^3 - 2\epsilon^2\alpha x^4$.
#
# (c) Dividing Eq. 4.1 by Eq. 4.2: $(x-1)(1-2\epsilon x) = (2-x)(1-\epsilon x)$. Expanding,
# $x - 1 - 2\epsilon x^2 + 2\epsilon x = 2 - x - 2\epsilon x + \epsilon x^2$, so $3\epsilon x^2 - (2 + 4\epsilon)x + 3 = 0$. Multiply by $d$.
#
# (d) Put $x \to d/x$, $\alpha\to 1/\alpha$ in B9 (in the form $x - 1 = \alpha x^3(d-x)/d^2$):
# $\frac{d-x}{x} = \frac{d^3}{\alpha x^3}\cdot\frac{d(x-1)/x}{d^2} = \frac{d^2(x-1)}{\alpha x^4}$, i.e. $\alpha x^3(d-x) = d^2(x-1)$: B9 again.
# The roots of the quadratic multiply to $d$, so they are $x_H$ and $d/x_H$, and the second has $\alpha_L = 1/\alpha_H$.
#
# (e) The roots merge when $(2d+4)^2 = 36d$, i.e. $d^2 - 5d + 4 = 0$, so $d = 4$ (the other root, $d=1$, is $U_{dd}=0$):
# $U_{dd} = 2\ln 2$, exactly the gain-1 voltage of Problem 3.7. Below it there is no window of $\alpha$ at all, not even
# $\alpha = 1$. At $d = 4$, $x = 2$ and $\alpha = 1$.
# ### END SOLUTION

# %% [markdown]
# ### A new tool: expanding in a small parameter
#
# Problem 4.2 solves the tangency exactly, but the answer is buried in a quadratic formula, and it's hard to see how
# $\alpha_H$ depends on $U_{dd}$. The papers do something different and very common in physics: they use the fact that
# $\epsilon = e^{-U_{dd}}$ is **small** ($0.018$ at $U_{dd} = 4$) to get a simple approximate answer, plus a
# systematic way to improve it. This is called a *perturbation expansion*, or an *expansion in a small parameter*.
# [SD] and [RU] use it all over their supplementary material, so it is worth learning carefully on an example you can
# check exactly.
#
# The idea in three steps:
#
# 1. **Guess the form of the answer** as a series in the small parameter, $x = x_0 + \epsilon x_1 + \epsilon^2 x_2 + \dots$,
#    with unknown numbers $x_0, x_1, x_2, \dots$ that do *not* depend on $\epsilon$.
# 2. **Substitute** it into the equation and multiply everything out.
# 3. **Collect powers of $\epsilon$.** The equation must hold for every small $\epsilon$, so the terms with $\epsilon^0$ must
#    cancel on their own, then the terms with $\epsilon^1$, and so on. That gives one equation per order. The order-0
#    equation is the problem with $\epsilon = 0$. Each later one turns out to be *linear* in the new unknown, so it is easy.
#
# **Problem 4.3 [pen + code].** A warm-up you can also solve exactly: the equation
#
# $$ \epsilon\,x^2 - x + 1 = 0, \qquad \epsilon \ll 1. $$
#
# (a) Solve it exactly with the quadratic formula. Evaluate both roots at $\epsilon = 0.01$.
#
# (b) Now pretend you can't. Substitute $x = x_0 + \epsilon x_1 + \epsilon^2 x_2$, multiply out, and collect the
# $\epsilon^0$, $\epsilon^1$ and $\epsilon^2$ terms. Solve the three equations in order for $x_0$, $x_1$, $x_2$. Which root
# of part (a) did you get?
#
# (c) Write `series_root(eps, order)`, which returns your series truncated after the $\epsilon^{\text{order}}$ term
# (order 0, 1 or 2). The cell plots the error against the exact root as a function of $\epsilon$. Read the slopes off
# the log-log plot. How does the error shrink as you keep more terms?
#
# (d) The series found only one root. Setting $\epsilon = 0$ turned a quadratic into the *linear* equation $-x + 1 = 0$,
# and a root was lost. That root is one where $\epsilon x^2$ is **not** small, because $x$ is big. Try the
# **scaling** $x = X/\epsilon$ with $X$ of order 1, and find the leading-order $X$. Does it match part (a)?
#
# The lesson of (d) is the most important one here. Before expanding, decide how big each unknown is, so that the
# terms you keep at leading order are the ones that actually balance.

# %%
def series_root(eps, order):
    """Small root of eps*x^2 - x + 1 = 0 from your series x0 + eps*x1 + eps^2*x2, truncated after eps**order."""
    ### BEGIN SOLUTION
    coefficients = [1.0, 1.0, 2.0]                   # x0, x1, x2
    return sum(c * eps**k for k, c in enumerate(coefficients[:order + 1]))
    ### END SOLUTION


eps = np.logspace(-4, -1, 50)
exact_small_root = (1 - np.sqrt(1 - 4 * eps)) / (2 * eps)
pt.check("series to order 2 at eps = 0.01", series_root(0.01, 2), (1 - np.sqrt(1 - 0.04)) / 0.02, rtol=2e-5)
for order in [0, 1, 2]:
    plt.loglog(eps, np.abs(series_root(eps, order) - exact_small_root), label=f"keep terms up to $\\epsilon^{order}$")
plt.xlabel(r"$\epsilon$"); plt.ylabel("error"); plt.legend(); plt.show()

# %% [markdown]
# ### BEGIN SOLUTION
# (a) $x = \dfrac{1 \pm\sqrt{1-4\epsilon}}{2\epsilon}$. At $\epsilon = 0.01$: $1.0102$ and $98.99$.
#
# (b) $\epsilon(x_0 + \epsilon x_1)^2 - (x_0 + \epsilon x_1 + \epsilon^2 x_2) + 1 = 0$, up to $\epsilon^2$:
# $\epsilon^0$: $1 - x_0 = 0$, so $x_0 = 1$. $\epsilon^1$: $x_0^2 - x_1 = 0$, so $x_1 = 1$. $\epsilon^2$: $2x_0x_1 - x_2 = 0$, so $x_2 = 2$.
# $x \approx 1 + \epsilon + 2\epsilon^2 = 1.0102$ at $\epsilon=0.01$: the small root.
#
# (c) Slopes 1, 2, 3: keeping terms up to $\epsilon^n$ leaves an error of order $\epsilon^{n+1}$. Each extra term buys
# another factor of $\epsilon$ in accuracy.
#
# (d) $X^2/\epsilon - X/\epsilon + 1 = 0$, i.e. $X^2 - X + \epsilon = 0$. At leading order $X(X - 1) = 0$; the new root is
# $X_0 = 1$ ($X_0 = 0$ is the small root again), so $x \approx 1/\epsilon = 100$. The exact value is $98.99$; the next term
# would give $1/\epsilon - 1$.
# ### END SOLUTION

# %% [markdown]
# **Problem 4.4 [pen].** Now apply this to the tangency equations 4.1–4.2.
#
# (a) *How big is $\alpha$?* First suppose the imbalance $\alpha$ stays fixed while $U_{dd}$ grows, so $a = \epsilon\alpha \to 0$.
# What do Eqs. 4.1 and 4.2 say about $x$ then? Show that they contradict each other. So there is no tangency unless
# $\epsilon\alpha$ stays finite: $\alpha$ must be of order $d$, which fits your rough guess $\ln\alpha \approx U_{dd}$ from
# Problem 3.8. That is why we wrote the equations in terms of $a = \alpha/d$.
#
# (b) *How big is $x$?* The $D_0$ tangency is at an input near 0 V, a few $V_T$ at most, so $x = e^{U_{in}}$ is of order 1
# while $d$ is huge. Which terms in Eqs. 4.1–4.2 are then small?
#
# (c) *Leading order.* Set $\epsilon = 0$ in Eqs. 4.1–4.2 and solve the two equations for $x_0$ and $a_0$. Show
#
# $$ x_0 = \frac32, \qquad a_0 = \frac{4}{27}, \qquad\text{so}\qquad \alpha_H \approx \frac{4}{27}\,d, \quad
#    \ln\alpha_H \approx U_{dd} - \ln\frac{27}{4} \approx U_{dd} - 1.91 \qquad\text{([SD] Eqs. B12–B14)}. $$
#
# (d) *First correction.* Substitute $x = x_0 + \epsilon x_1$ and $a = a_0 + \epsilon a_1$, keep everything up to order
# $\epsilon$, and collect the $\epsilon^1$ terms. *Hints:* $(x_0 + \epsilon x_1)^3 \approx x_0^3 + 3x_0^2\,\epsilon x_1$, and
# anything with two factors of $\epsilon$ is dropped. You get two **linear** equations for $x_1$ and $a_1$. Show that
# $a_1 = 2/9$ and $x_1 = 3/8$, so
#
# $$ \alpha_H \approx \frac{4}{27}\,d + \frac{2}{9}. $$
#
# (e) In words: an inverter survives NMOS/PMOS imbalance up to about $U_{dd} - 1.9$ in $\ln\alpha$. Where on the VTC does
# the failure happen, in $V_T$ above 0 V?

# %% [markdown]
# ### BEGIN SOLUTION
# (a) With $a \to 0$, Eq. 4.1 says $x = 1$ and Eq. 4.2 says $x = 2$. Both can't hold, so no tangency: a gate whose
# imbalance stays fixed only gets healthier as $U_{dd}$ grows. A tangency needs $a = \alpha/d$ to stay finite.
#
# (b) The terms $\epsilon x$ and $2\epsilon x$ next to 1 in the brackets.
#
# (c) With $\epsilon = 0$: $x_0 - 1 = a_0x_0^3$ and $2 - x_0 = a_0x_0^3$. The right sides are equal, so $x_0 - 1 = 2 - x_0$:
# $x_0 = 3/2$. Then $a_0 = (1/2)/(27/8) = 4/27$.
#
# (d) The order-$\epsilon$ terms of Eq. 4.1 are $x_1 = a_1x_0^3 + 3a_0x_0^2\,x_1 - a_0x_0^4$, and of Eq. 4.2,
# $-x_1 = a_1x_0^3 + 3a_0x_0^2\,x_1 - 2a_0x_0^4$. With $x_0^3 = 27/8$, $3a_0x_0^2 = 1$ and $a_0x_0^4 = 3/4$:
# the first gives $\tfrac{27}{8}a_1 = \tfrac34$, so $a_1 = 2/9$; the second gives $-2x_1 = \tfrac34 - \tfrac32$, so $x_1 = 3/8$.
# Then $\alpha_H = d\,a \approx d(a_0 + \epsilon a_1) = \tfrac{4}{27}d + \tfrac29$.
#
# (e) At $x \approx 3/2$, i.e. $U_{in} \approx \ln(3/2) \approx 0.4\,V_T$ above ground: failure is decided by how the gate
# treats inputs that have drooped by less than half a $V_T$.
# ### END SOLUTION

# %% [markdown]
# **Problem 4.5 [code].** Implement the exact $\alpha_H$ (the smaller root of Problem 4.2(c)'s quadratic, put into
# Eq. 4.1), the leading-order $\alpha_H \approx 4d/27$, and the first-order $\alpha_H \approx 4d/27 + 2/9$. Then check them
# against an **independent measurement**: write `n_crossings`, which counts how many times a measured VTC crosses
# $\Pi$. The given `critical_alpha_measured` uses it with `pt.measure_vtc` to find the critical $\alpha$ by bisection at a
# few supply voltages.

# %%
def alpha_H_exact(Udd):
    """Exact critical ratio from Problem 4.2: returns (alpha_H, x_H), with x_H the smaller root of the quadratic."""
    ### BEGIN SOLUTION
    d = np.exp(np.asarray(Udd, float))
    b = 2 * d + 4
    x = 6 * d / (b + np.sqrt(b**2 - 36 * d))         # smaller root = the maximum (written to avoid cancellation)
    return d**2 * (x - 1) / (x**3 * (d - x)), x       # Eq. 4.1 solved for alpha = d * a
    ### END SOLUTION


def alpha_H_leading(Udd):
    """Leading order: alpha_H ~ 4 d / 27."""
    ### BEGIN SOLUTION
    return 4 * np.exp(np.asarray(Udd, float)) / 27
    ### END SOLUTION


def alpha_H_first_order(Udd):
    """Leading order plus the first correction of Problem 4.4(d)."""
    ### BEGIN SOLUTION
    return 4 * np.exp(np.asarray(Udd, float)) / 27 + 2 / 9
    ### END SOLUTION


def n_crossings(Uin, Uout, Udd):
    """Number of crossings of the curve (Uin, Uout) with the line Uout = Udd - Uin (last axis = input grid)."""
    ### BEGIN SOLUTION
    f = Uout - (Udd - Uin)
    return np.sum(np.diff(np.sign(f), axis=-1) != 0, axis=-1)
    ### END SOLUTION


def critical_alpha_measured(Udd, n_grid=3000, iters=30):
    """Bisect on ln(alpha) for the onset of failure, using simulated VTCs only."""
    Uin = np.linspace(0, Udd, n_grid)
    lo, hi = 0.0, Udd + 2.0                          # regenerates at alpha = 1; fails well before ln(alpha) = U_dd + 2
    for _ in range(iters):
        mid = (lo + hi) / 2
        ok = n_crossings(Uin, pt.measure_vtc(Uin, Udd, np.exp(mid), 1.0), Udd) == 3
        lo, hi = (mid, hi) if ok else (lo, mid)
    return np.exp((lo + hi) / 2)


U_test = np.array([2.0, 3.0, 4.0, 6.0])
measured = np.array([critical_alpha_measured(U) for U in U_test])
pt.check("exact alpha_H vs simulated VTCs", alpha_H_exact(U_test)[0], measured, rtol=2e-3)
pt.check("leading order at U_dd = 6 (should be close)", alpha_H_leading(6.0), measured[-1], rtol=1e-2)
pt.check("first order at U_dd = 4 (should be very close)", alpha_H_first_order(4.0), measured[2], rtol=2e-3)

# %% [markdown]
# Now reproduce [SD] Fig. S3(a): exact versus the expansion, as a function of $U_{dd}$.

# %%
U = np.linspace(2 * np.log(2) + 1e-3, 8, 300)
aH, xH = alpha_H_exact(U)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].plot(U, np.log(aH), label=r"exact $\ln\alpha_H$")
axs[0].plot(U, np.log(alpha_H_leading(U)), "--", label=r"leading order $U_{dd}-\ln(27/4)$")
axs[0].plot(U, np.log(alpha_H_first_order(U)), ":", lw=2, label=r"first order, $4d/27 + 2/9$")
axs[0].plot(U_test, np.log(measured), "ko", label="bisection on simulated VTCs")
axs[0].set_xlabel(r"$U_{dd}$"); axs[0].set_ylabel(r"$\ln\alpha_H$"); axs[0].legend()
axs[1].plot(U, xH, label=r"exact $x_H$"); axs[1].axhline(1.5, color="C1", ls="--", label="leading order 3/2")
axs[1].plot(U, 1.5 + 3 / (8 * np.exp(U)), ":", color="C2", lw=2, label=r"first order $3/2 + 3\epsilon/8$")
axs[1].set_xlabel(r"$U_{dd}$"); axs[1].set_ylabel(r"$x_H = e^{U_{in}}$ at tangency"); axs[1].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# Two things to notice. The leading-order result is already good to a few percent in $\alpha_H$ by $U_{dd}\approx4$
# (about 100 mV), and the first correction brings it to about 0.1%: each order buys roughly another factor of
# $\epsilon$, as in the warm-up. And the tangency point barely moves from $x = 3/2$, i.e. $U_{in}\approx 0.4$.
#
# ## 4.3 The probability that a random inverter fails
#
# From Module 2, $\ln\alpha\sim\mathcal N(\mu,\sigma^2)$ with $\mu=\mu_n-\mu_p$ and $\sigma^2=\sigma_n^2+\sigma_p^2$.
#
# An inverter fails in one of two ways. Either the NMOS is too strong, $\alpha > \alpha_H$, and $D_0$ disappears; or
# the PMOS is too strong, $\alpha < \alpha_L = 1/\alpha_H$, and $D_1$ disappears. The two can't happen at once, so their
# probabilities add:
#
# $$ P_g = P(\alpha > \alpha_H) + P(\alpha < 1/\alpha_H). $$
#
# **Problem 4.6 [pen].** Turn this into a formula.
#
# (a) $\alpha$ itself is log-normal, but $\ln\alpha$ is Gaussian, which is easier to work with. Take logs to rewrite
# both events as conditions on $\ln\alpha$. (The logarithm is increasing, so inequalities keep their direction.)
#
# (b) *Standardize.* $Z = (\ln\alpha - \mu)/\sigma$ is a standard normal variable (mean 0, standard deviation 1).
# Rewrite each event as a condition on $Z$.
#
# (c) Recall from Module 2 (Section 2.4) that $\Phi(z) = P(Z < z)$, and that by the symmetry of the Gaussian,
# $P(Z > z) = \Phi(-z)$. Write each probability in terms of $\Phi$ and add them. You should get
#
# $$ P_g = \Phi\!\left(\frac{-\ln\alpha_H-\mu}{\sigma}\right) + \Phi\!\left(\frac{-\ln\alpha_H+\mu}{\sigma}\right) \qquad\text{([SD] Eq. B21)}. $$
#
# *Sanity check:* at $U_{dd} = 4$, $\ln\alpha_H \approx 2.12$ (Problem 4.5). With $\mu = 0$ and $\sigma = 1$ you should get
# $P_g \approx 3.4\%$ (`norm.cdf` evaluates $\Phi$).
#
# (d) *Which $\mu$ is best?* The figure below draws the density of $\ln\alpha$ with the two failure regions shaded, for
# $\mu = 0$ and for $\mu = 0.7$. Moving $\mu$ to the right shrinks the left tail and grows the right one. Use the
# picture to argue that the gain on the right is bigger than the loss on the left, so $P_g$ goes up. *Hint:* the
# density is much higher near the boundary that $\mu$ moves toward. (If you want the calculus version: differentiate
# $P_g$ with respect to $\mu$ using $d\Phi/dz = \varphi(z)$, and show the derivative is zero at $\mu = 0$ and has the same
# sign as $\mu$.)
#
# (e) $\mu = \mu_n - \mu_p$ is the difference between the *typical* (median) log-strengths of the NMOS and the PMOS.
# What does $\mu = 0$ ask a designer to do? Holes move 2–3 times more slowly than electrons, so for the same size a PMOS
# is weaker than an NMOS. How would you compensate?

# %%
Udd, sigma = 4.0, 1.0
lnaH = np.log(alpha_H_exact(Udd)[0])
z = np.linspace(-5, 5, 600)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
for ax, mu in zip(axs, [0.0, 0.7]):
    density = norm.pdf(z, mu, sigma)
    ax.plot(z, density, "k")
    for region in [z > lnaH, z < -lnaH]:
        ax.fill_between(z, density, where=region, color="C3", alpha=0.5)
    ax.axvline(lnaH, color="C3", ls="--"); ax.axvline(-lnaH, color="C3", ls="--")
    P = norm.cdf((-lnaH - mu) / sigma) + norm.cdf((-lnaH + mu) / sigma)
    ax.set_title(fr"$\mu = {mu}$:  $P_g = {100 * P:.1f}\%$")
    ax.set_xlabel(r"$\ln\alpha$")
axs[0].text(lnaH + 0.1, 0.3, r"$\ln\alpha_H$", color="C3"); axs[0].text(-lnaH - 1.3, 0.3, r"$-\ln\alpha_H$", color="C3")
axs[0].set_ylabel("density"); plt.tight_layout(); plt.show()

# %% [markdown]
# ### BEGIN SOLUTION
# (a) $\alpha > \alpha_H \iff \ln\alpha > \ln\alpha_H$, and $\alpha < 1/\alpha_H \iff \ln\alpha < -\ln\alpha_H$.
#
# (b) $Z > \dfrac{\ln\alpha_H - \mu}{\sigma}$ and $Z < \dfrac{-\ln\alpha_H - \mu}{\sigma}$.
#
# (c) $P\!\left(Z > \frac{\ln\alpha_H-\mu}{\sigma}\right) = \Phi\!\left(\frac{-\ln\alpha_H+\mu}{\sigma}\right)$ and
# $P\!\left(Z < \frac{-\ln\alpha_H-\mu}{\sigma}\right) = \Phi\!\left(\frac{-\ln\alpha_H-\mu}{\sigma}\right)$. Sum: B21.
# Check: $2\Phi(-2.118) = 0.034$.
#
# (d) Moving $\mu$ right by a small $\delta$ moves the right boundary *closer* to the peak, where the density is high,
# so the right tail gains about $\delta\cdot\varphi$(near boundary) of area. The left boundary moves *farther* from the
# peak, where the density is lower, so the left tail loses less. Net: $P_g$ grows. Calculus:
# $\frac{\partial P_g}{\partial\mu} = \frac1\sigma\left[\varphi\!\left(\frac{\ln\alpha_H-\mu}{\sigma}\right)-\varphi\!\left(\frac{\ln\alpha_H+\mu}{\sigma}\right)\right]$,
# zero at $\mu=0$ and with the sign of $\mu$, since $\varphi$ decreases away from 0. So $\mu=0$ is the minimum.
#
# (e) Size the transistors so that the median NMOS and PMOS strengths are equal. Since a PMOS is intrinsically weaker
# per unit width, it is made 2–3 times wider.
# ### END SOLUTION

# %% [markdown]
# **Problem 4.7 [code].** Test Eq. B21 with a Monte Carlo experiment that never uses it. At $U_{dd}=4$, for each
# $\sigma\in\{0.8, 1.0, 1.5, 2.0\}$:
#
# 1. draw $N=4000$ inverters with $\ln\alpha_n, \ln\alpha_p$ i.i.d. $\mathcal N(0,\sigma^2/2)$ (so $\ln\alpha$ has variance $\sigma^2$);
# 2. measure all $N$ VTCs on a grid of 400 input voltages **in one batched call** to `pt.measure_vtc` (strengths of shape
#    `(N, 1)`, inputs of shape `(1, 400)` broadcast to `(N, 400)` simulations);
# 3. count the failures with `n_crossings`.
#
# Write this as `mc_failure_fraction(sigma, Udd, N, Uin)`, returning the fraction of the $N$ inverters that fail. The
# cell runs it for each $\sigma$, compares with B21 using binomial error bars $\sqrt{P(1-P)/N}$, and plots both.
# This takes about a minute.

# %%
Udd, N, M = 4.0, 4000, 400
sigmas = np.array([0.8, 1.0, 1.5, 2.0])
Uin = np.linspace(0, Udd, M)


def mc_failure_fraction(sigma, Udd, N, Uin):
    """Fraction of N random inverters (ln alpha_n, ln alpha_p iid N(0, sigma^2/2)) whose VTC, measured on the input
    grid Uin in one batched pt.measure_vtc call, does not cross Pi three times. Use the notebook's `rng`."""
    ### BEGIN SOLUTION
    a_n = np.exp(rng.normal(0, sigma / np.sqrt(2), (N, 1)))
    a_p = np.exp(rng.normal(0, sigma / np.sqrt(2), (N, 1)))
    g = pt.measure_vtc(Uin[None, :], Udd, a_n, a_p)            # (N, M) simulations
    return np.mean(n_crossings(Uin, g, Udd) != 3)
    ### END SOLUTION


P_mc = np.array([mc_failure_fraction(s, Udd, N, Uin) for s in sigmas])

lnaH = np.log(alpha_H_exact(Udd)[0])
P_theory = 2 * norm.cdf(-lnaH / sigmas)
err = np.sqrt(P_theory * (1 - P_theory) / N)
for s, pm, pth, e in zip(sigmas, P_mc, P_theory, err):
    print(f"sigma = {s:.1f}:  Monte Carlo {pm:.4f}   B21 {pth:.4f}   ({(pm - pth) / e:+.1f} standard errors)")
pt.check("Monte Carlo within 3 standard errors of B21", np.all(np.abs(P_mc - P_theory) < 3 * err), 1.0)

s_grid = np.linspace(0.6, 2.2, 200)
plt.semilogy(s_grid, 2 * norm.cdf(-lnaH / s_grid), label="B21, exact $\\alpha_H$")
plt.semilogy(s_grid, 2 * norm.cdf(-np.log(alpha_H_leading(Udd)) / s_grid), "--", label="B21, leading-order $\\alpha_H$")
plt.errorbar(sigmas, P_mc, yerr=err, fmt="ko", label=f"project_ekv, N = {N}")
plt.xlabel(r"$\sigma$"); plt.ylabel(r"$P_g$"); plt.title(r"$U_{dd}=4$"); plt.legend(); plt.show()

# %% [markdown]
# ## 4.4 How fast does $P_g$ fall with voltage?
#
# **Problem 4.8 [pen + code].** Using the leading-order $\alpha_H$ and the tail asymptotics of Module 2, show that for
# $\mu=0$ and small $P_g$
#
# $$ \ln P_g \approx -\frac{\left(U_{dd}-\ln\frac{27}{4}\right)^2}{2\sigma^2} + (\text{slowly varying}). $$
#
# The energy to switch a gate is $CV_{dd}^2 \propto U_{dd}^2$, so this says the failure rate falls roughly like
# $e^{-\text{const}\times\text{energy}}$ (the closing remark of [SD] SM Sec. B.1). For $\sigma=1$, what $U_{dd}$ (and how many mV)
# gives $P_g=10^{-6}$? $10^{-12}$? Answer with `norm.isf` and the exact $\alpha_H$.

# %% [markdown]
# ### BEGIN SOLUTION
# $P_g = 2\Phi(-z)$ with $z = \ln\alpha_H/\sigma \approx (U_{dd}-\ln\frac{27}{4})/\sigma$, and $\ln\Phi(-z)\approx -z^2/2 - \ln(z\sqrt{2\pi})$.
# The quadratic term dominates; the log term is the "slowly varying" part.
# ### END SOLUTION

# %%
from scipy.optimize import brentq

def Udd_for_Pg(Pg, sigma):
    ### BEGIN SOLUTION
    z = norm.isf(Pg / 2)                                     # need ln(alpha_H) = sigma * z
    return brentq(lambda U: np.log(alpha_H_exact(U)[0]) - sigma * z, 2 * np.log(2) + 1e-9, 30)
    ### END SOLUTION

VT_mV = 1e3 * pt.thermal_voltage(300)
for Pg in [1e-3, 1e-6, 1e-12]:
    U_req = Udd_for_Pg(Pg, 1.0)
    print(f"P_g = {Pg:.0e}:  U_dd = {U_req:.2f}  ({U_req * VT_mV:.0f} mV);  "
          f"leading order: {np.log(27 / 4) + norm.isf(Pg / 2):.2f}")
pt.check("P_g at the U_dd you found", 2 * norm.cdf(-np.log(alpha_H_exact(Udd_for_Pg(1e-6, 1.0))[0])), 1e-6, rtol=1e-6)

# %% [markdown]
# A one-in-a-million gate failure rate costs only about 175 mV, and a one-in-a-trillion rate about 230 mV, for
# $\sigma=1$. Static failure of single gates is *not* what keeps commercial chips at 1 V.
#
# ## 4.5 Why $P_g$ matters, and a first look at wires
#
# A real circuit has thousands of gates. You might guess that a circuit of $N$ gates fails with probability $\approx NP_g$:
# "one bad gate breaks it". [SD] shows that this is far too pessimistic. Their Monte Carlo experiments on adders and
# multipliers find ([SD] main-text Eq. 3, Fig. 2)
#
# $$ P_f \approx c\,N\,P_g^{\,k}, $$
#
# with $k>1$ growing as $V_{dd}$ drops: a circuit fails only when a *cluster* of about $k$ neighbouring gates fails together,
# because healthy neighbours clean up after a single bad gate. Here is that effect in the simplest possible "circuit".
#
# A long on-chip wire is driven by a chain of **repeaters**: inverters spaced along the wire, each driving the next
# segment. Model a link as a chain of 8 balanced inverters at $U_{dd}=4$, and make stage 4 bad: $\alpha_n$ of that
# stage alone is $e^{\lambda}$, with $\lambda$ swept from $\ln\alpha_H$ upward. So stage 4 never regenerates. For each
# $\lambda$, the cell below sends a clean 0 and a clean 1 into the chain and checks whether the final output is the right
# logic value (closer to the right rail than to $V_{dd}/2$).

# %%
Udd, n_stages, bad = 4.0, 8, 3                    # stage index 3 = the 4th inverter
lams = np.linspace(np.log(alpha_H_exact(Udd)[0]), Udd + 1.5, 60)
a_n = np.ones((lams.size, n_stages))
a_n[:, bad] = np.exp(lams)
chain = pt.InverterChain(n_stages, alpha_n=a_n, alpha_p=1.0)    # one chain per lambda, simulated as a batch

correct = []
for V0, want_high in [(0.0, False), (Udd, True)]:     # 8 inversions: output should equal the input bit
    q = chain.settled_charges(Udd, V0)
    V = ekv.charges_to_voltages(chain.compiled, chain.sources(Udd, V0), q)   # (len(lams), n_stages)
    out = V[:, -1]
    correct.append(out > Udd / 2 if want_high else out < Udd / 2)
    plt.plot(lams, V[:, bad], label=f"stage 4 output (chain input {int(want_high)}, should be {int(want_high)})")
link_ok = np.logical_and(*correct)
lam_break = lams[np.argmin(link_ok)] if not link_ok.all() else np.inf
plt.axvline(np.log(alpha_H_exact(Udd)[0]), color="k", ls=":", label=r"$\ln\alpha_H$ (stage 4 stops regenerating)")
plt.axvline(lam_break, color="C3", ls="--", label="link delivers the wrong bit")
plt.axhline(Udd / 2, color="gray", lw=0.8)
plt.xlabel(r"$\lambda = \ln\alpha_n$ of stage 4"); plt.ylabel(r"voltage [$V_T$]")
plt.legend(fontsize=9, loc="center left", bbox_to_anchor=(0.02, 0.3)); plt.show()
print(f"stage 4 non-regenerating from lambda = {lams[0]:.2f}; link still correct up to lambda = {lam_break:.2f}")

# %% [markdown]
# **The bad stage is masked.** From $\ln\alpha_H \approx 2.1$ all the way up to $\lambda \approx U_{dd} = 4$, the link
# still delivers the right bit, even though stage 4 has lost its $D_0$ fixed point. Stages 1–3 hand it an almost
# perfect 0, so its logic-1 output, though drooped, is still well above the switching point of stage 5. Stage 5 is
# healthy, so it restores the droop, and the error never propagates. The link only breaks when stage 4's output for a
# clean input crosses stage 5's switching point, $V_{dd}/2$, which (Problem 3.8) happens at $\alpha \approx d$.
#
# **So a link is much more reliable than "$k$ repeaters, each failing with probability $P_g$".** A single
# non-regenerating repeater is usually harmless. The link fails only when one stage is *extremely* bad (much rarer
# than $P_g$), or when several neighbouring stages are bad together, so that droop builds up through them faster than
# the healthy stages can remove it. Counting such clusters gives $P_f \propto k\,P_g^{\,k'}$ for some cluster size $k'$:
# the [SD] law, applied to a wire. Working out $k'$ for a repeated wire, and how it depends on $U_{dd}$ and on the
# wire's capacitance, is a natural first research question for interconnect.

# %% [markdown]
# ## Summary
#
# * An inverter regenerates iff its VTC crosses $\Pi$ three times. Failure starts at a tangency between $g$ and $\Pi$.
# * Tangency gives two equations (B9, B10) for two unknowns, the tangency point $x$ and the critical $\alpha$. The gate
#   works iff $1/\alpha_H<\alpha<\alpha_H$. Exactly, $x_H$ is a root of a quadratic; expanding in $\epsilon = e^{-U_{dd}}$
#   gives $\alpha_H \approx \frac{4}{27}e^{U_{dd}} + \frac29$.
# * Expansion in a small parameter: guess a series, substitute, collect powers. Choose the scaling of each unknown first,
#   so the leading-order terms balance.
# * With $\ln\alpha\sim\mathcal N(\mu,\sigma^2)$, $P_g$ is a sum of two Gaussian tails (B21), minimized by balanced sizing.
#   We checked it against 16 000 simulated inverters.
# * $\ln P_g \approx -(U_{dd}-1.91)^2/2\sigma^2$: failure probability falls like the exponential of the switching energy.
# * One bad gate is usually masked by its neighbours; circuits fail through clusters ([SD] Eq. 3).
#
# **Reading now:** [SD] SM Sec. B.1 in full (you have now derived every equation in it), then [SD] main text from
# "Empirical power law" through "Regeneration condition" and Fig. 3, which generalizes $\Pi$ to two-input gates.
