# %% [markdown]
# # Module 2 — Variation: why every transistor is a random variable
#
# **Goals.** By the end of this module you should be able to
#
# 1. explain why manufacturing variation in the threshold voltage makes subthreshold currents **log-normally**
#    distributed, and estimate how wide that distribution is;
# 2. compute the median, mean, and mean inverse of a log-normal variable, and say what each one means for leakage
#    and for speed;
# 3. find the distribution of a ratio of transistor strengths, $\alpha = I_n/I_p$;
# 4. work with Gaussian tails: $\Phi$, $\Phi^{-1}$, and the asymptotic (Mills-ratio) approximation;
# 5. run your first batched Monte Carlo experiment with `project_ekv`.
#
# **You need** Module 1 (the subthreshold I–V curve) and the idea of a probability density. No prior statistics
# course is assumed; this module is also the probability primer for Modules 4–6.
#
# > **In the papers.** This module unpacks [SD] main-text Eqs. 7–8 and SM Eqs. B19–B20, and [RU] main-text
# > Eqs. 1–2. It also explains where the $\sigma^2$ in [RU] Eq. 6 and the factor $e^{-\sigma^2/2}$ in [RU] Eq. 9 come from.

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
rng = np.random.default_rng(2026)

# %% [markdown]
# ## 2.1 Where the randomness comes from
#
# In Module 1 the NMOS current was $I_{ds} = I_n\,e^{U_g-U_s}\left(1-e^{U_s-U_d}\right)$. The strength $I_n$ hides the
# **threshold voltage** $V_{th}$, the gate voltage at which the channel "turns on". Lowering the energy barrier in the
# channel by $V_{th}$ costs a Boltzmann factor, so
#
# $$ I_n \propto e^{-V_{th}/V_T}. $$
#
# No two transistors on a chip have the same $V_{th}$. The channel of a modern transistor contains only a few
# hundred dopant atoms, and exactly how many land in each device, and where, is random. The resulting threshold
# voltage is very well described by a Gaussian ([RU] Eq. 2, [SD] Eq. 8):
#
# $$ -\frac{V_{th}}{V_T} \sim \mathcal N(\mu, \sigma^2) \quad\Longrightarrow\quad \ln\frac{I_n}{I_0} = \ln\alpha_n \sim \mathcal N(\mu_n, \sigma_n^2). $$
#
# The exponent of a Gaussian is a **log-normal** random variable. Notice what the exponential does to the scale of the
# problem: $\sigma = \sigma_{V_{th}}/V_T$. A threshold spread that is small compared with $V_{th}$ itself (tens of mV out
# of a few hundred) becomes an $O(1)$ spread in $\ln I$, i.e. a factor-of-$e$ spread in current.
#
# **How big is $\sigma_{V_{th}}$?** Pelgrom's law says the spread averages down with the gate area,
#
# $$ \sigma_{V_{th}} = \frac{A_{V_T}}{\sqrt{W L}}, $$
#
# where $A_{V_T}$ is a process constant. Modern processes have $A_{V_T}$ of order 1–3 mV·µm, and minimum-size transistors
# have $\sqrt{WL}$ of order 0.03–0.1 µm.
#
# **Problem 2.1 [pen].** (a) With $A_{V_T} = 2$ mV·µm and a $W\times L = 100\,\text{nm}\times 40\,\text{nm}$ device,
# estimate $\sigma_{V_{th}}$ and $\sigma$ at 300 K. (b) By what factor does $\sigma$ drop if you double both $W$ and $L$?
# (c) The gate capacitance, and so the energy to switch the gate, is proportional to $WL$. Write the switching energy
# of one transistor as a function of $\sigma$. What does this suggest about simply "making transistors bigger" to beat
# variation?

# %% [markdown]
# ### BEGIN SOLUTION
# (a) $\sqrt{WL} = \sqrt{0.1\times0.04}\ \mu\text{m} = 0.063\ \mu$m, so $\sigma_{V_{th}} \approx 2/0.063 \approx 32$ mV and
# $\sigma = 32/25.85 \approx 1.2$.
# (b) Area goes up by 4, so $\sigma$ halves.
# (c) $\sigma \propto (WL)^{-1/2}$ means $WL \propto 1/\sigma^2$, so $E_{\rm switch} \propto C \propto 1/\sigma^2$. Halving
# $\sigma$ costs 4× the energy. Since the whole point of low voltage is to save energy (Module 0), upsizing is an expensive
# way to buy reliability; the papers instead ask how to live with $\sigma \sim 1$.
# ### END SOLUTION

# %%
def sigma_vth_mV(A_VT, W, L):
    """Pelgrom's law: standard deviation of V_th [mV], for A_VT in mV·µm and W, L in µm."""
    ### BEGIN SOLUTION
    return A_VT / np.sqrt(W * L)
    ### END SOLUTION


VT_mV = 1e3 * pt.thermal_voltage(300)
sigma_Vth = sigma_vth_mV(2.0, 0.1, 0.04)
print(f"sigma_Vth = {sigma_Vth:.1f} mV  ->  sigma = sigma_Vth / V_T = {sigma_Vth / VT_mV:.2f}")

# %% [markdown]
# ## 2.2 The log-normal distribution
#
# Let $I = e^{Z}$ with $Z \sim \mathcal N(\mu, \sigma^2)$ (we measure currents in units of $I_0$).
#
# **Problem 2.2 [pen].**
#
# (a) By change of variables, show that the density of $I$ is
# $\;p(I) = \dfrac{1}{I\,\sigma\sqrt{2\pi}}\exp\!\left[-\dfrac{(\ln I-\mu)^2}{2\sigma^2}\right]$.
#
# (b) Show that the **median** of $I$ is $e^{\mu}$.
#
# (c) Show that $\mathbb E[I^k] = e^{k\mu + k^2\sigma^2/2}$ for any real $k$. *Hint:* $\mathbb E[e^{kZ}]$; complete the square.
# Hence $\mathbb E[I] = e^{\mu+\sigma^2/2}$ and $\mathbb E[1/I] = e^{-\mu+\sigma^2/2}$.
#
# (d) Interpret. The leakage through an off transistor is proportional to $I$; the time for an on transistor to charge a
# node is proportional to $1/I$. What happens to *average* leakage and *average* delay as $\sigma$ grows with the median
# held fixed?

# %% [markdown]
# ### BEGIN SOLUTION
# (a) $P(I\le i) = P(Z \le \ln i)$; differentiate: $p(i) = \varphi_{\mu,\sigma}(\ln i)\cdot \frac{1}{i}$.
#
# (b) $P(I \le e^\mu) = P(Z\le\mu) = 1/2$.
#
# (c) $\mathbb E[e^{kZ}] = \int \frac{dz}{\sigma\sqrt{2\pi}} e^{kz - (z-\mu)^2/2\sigma^2}$. Completing the square,
# $kz - \frac{(z-\mu)^2}{2\sigma^2} = -\frac{(z-\mu-k\sigma^2)^2}{2\sigma^2} + k\mu + \frac{k^2\sigma^2}{2}$, and the
# remaining Gaussian integrates to 1.
#
# (d) Both go **up**, by the same factor $e^{\sigma^2/2}$. The upper tail of $I$ makes a few devices very leaky, and that
# dominates average leakage; the lower tail makes a few devices very slow, and that dominates average delay. Variation
# costs you twice. In [RU] the energy per operation is (charging) + (leakage current) × (clock period), and both the
# leakage and the clock period pick up $e^{\sigma^2/2}$: the product is the $e^{\sigma^2}$ in [RU] Eq. 8, which becomes
# the $\sigma^2$ term in $V_\Delta$ ([RU] Eq. 6). The denominator of [RU] Eq. 9, $e^{\mu-\sigma^2/2}$, is exactly
# $1/\mathbb E[1/I]$: the "typical current" that sets the *average* gate delay.
# ### END SOLUTION

# %% [markdown]
# **Problem 2.3 [code].** Implement the three formulas and check them against a Monte Carlo experiment: draw
# $10^6$ samples of $I$ for $\mu = -0.3$, $\sigma = 0.7$ and compare.

# %%
def lognormal_pdf(I, mu, sigma):
    ### BEGIN SOLUTION
    I = np.asarray(I, float)
    return np.exp(-(np.log(I) - mu) ** 2 / (2 * sigma**2)) / (I * sigma * np.sqrt(2 * np.pi))
    ### END SOLUTION

def lognormal_moment(k, mu, sigma):
    """E[I^k] for I = exp(N(mu, sigma^2))."""
    ### BEGIN SOLUTION
    return np.exp(k * mu + k**2 * sigma**2 / 2)
    ### END SOLUTION

mu, sigma = -0.3, 0.7
I = np.exp(rng.normal(mu, sigma, 1_000_000))
pt.check("median", np.exp(mu), np.median(I), rtol=5e-3)
pt.check("mean of I", lognormal_moment(1, mu, sigma), I.mean(), rtol=5e-3)
pt.check("mean of 1/I", lognormal_moment(-1, mu, sigma), (1 / I).mean(), rtol=5e-3)
counts, edges = np.histogram(I, bins=np.linspace(0.01, 4, 200), density=False)
centers, width = (edges[1:] + edges[:-1]) / 2, edges[1] - edges[0]
pt.check("pdf vs histogram (bins with >10000 counts)",
         lognormal_pdf(centers, mu, sigma)[counts > 10000], (counts / (len(I) * width))[counts > 10000], rtol=0.05)

# %% [markdown]
# Now look at the shape. On a linear axis a log-normal with $\sigma \gtrsim 1$ is a spike near zero with a long tail; on a
# log axis it is just a Gaussian. Get used to plotting currents and delays on log axes.

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for s in [0.25, 1.0, 2.0]:
    samples = np.exp(rng.normal(0, s, 200_000))
    bins = np.linspace(0, 6, 121)          # normalize by ALL samples: density=True would ignore those beyond 6
    axs[0].hist(samples, bins=bins, weights=np.full(samples.size, 1 / (samples.size * (bins[1] - bins[0]))),
                histtype="step", label=fr"$\sigma={s}$")
    axs[1].hist(np.log10(samples), bins=120, density=True, histtype="step", label=fr"$\sigma={s}$")
    grid = np.linspace(0.01, 6, 400)
    axs[0].plot(grid, lognormal_pdf(grid, 0, s), "k", lw=0.6)
axs[0].set_xlabel(r"$I/I_0$"); axs[0].set_ylim(0, 2); axs[0].legend()
axs[1].set_xlabel(r"$\log_{10}(I/I_0)$"); axs[1].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **Problem 2.4 [code + pen].** Heavy tails make averages hard to estimate. Write `running_mean(samples)`, which returns
# the array whose $k$-th entry is the mean of the first $k+1$ samples. The cell then plots the running mean of $I$
# against the number of samples $N$ (log axis) for five independent runs at $\sigma = 2$, together with the exact
# mean. Then show on paper that the relative standard deviation of the sample mean is $\sqrt{e^{\sigma^2}-1}/\sqrt N$. How
# many samples do you need for 1% accuracy at $\sigma=1$ and at $\sigma=2$? Keep this in mind whenever a Monte Carlo
# estimate of a mean leakage or mean delay looks noisy.

# %%
def running_mean(samples):
    """Array of the same length as `samples` whose k-th entry is the mean of samples[0], ..., samples[k]."""
    ### BEGIN SOLUTION
    return np.cumsum(samples) / np.arange(1, len(samples) + 1)
    ### END SOLUTION


test = rng.normal(size=1000)
pt.check("running mean", running_mean(test)[[0, 9, 999]], [test[:1].mean(), test[:10].mean(), test.mean()], rtol=1e-12)

sigma = 2.0
Ns = np.arange(1, 200_001)
for run in range(5):
    plt.semilogx(Ns, running_mean(np.exp(rng.normal(0, sigma, Ns[-1]))), lw=0.8)
plt.axhline(lognormal_moment(1, 0, sigma), color="k", ls="--", label="exact mean")
plt.xlabel("number of samples $N$"); plt.ylabel("running mean of $I$"); plt.ylim(0, 15); plt.legend(); plt.show()

# %% [markdown]
# ### BEGIN SOLUTION
# $\mathrm{Var}[\bar I_N] = \mathrm{Var}[I]/N = (\mathbb E[I^2]-\mathbb E[I]^2)/N = e^{2\mu+\sigma^2}(e^{\sigma^2}-1)/N$, so the
# relative standard deviation is $\sqrt{e^{\sigma^2}-1}/\sqrt N$. For 1%: $N = 10^4(e^{\sigma^2}-1)$, i.e. about
# $1.7\times10^4$ at $\sigma=1$ but $5.4\times10^5$ at $\sigma=2$. And that's the *standard deviation*; for $\sigma=2$ the
# sample mean is also badly skewed (it is usually too low, with occasional big jumps), as the plot shows.
# ### END SOLUTION

# %% [markdown]
# ## 2.3 Ratios of strengths
#
# Module 3 will show that the static behaviour of an inverter depends only on the ratio $\alpha = \alpha_n/\alpha_p$.
# The NMOS and PMOS are separate devices with independent variations.
#
# **Problem 2.5 [pen + code].** Show that $\ln\alpha \sim \mathcal N(\mu_n-\mu_p,\ \sigma_n^2+\sigma_p^2)$
# ([SD] Eqs. B19–B20). Then write `log_alpha_params`, which returns the mean and standard deviation of $\ln\alpha$;
# the cell checks it by Monte Carlo for $\mu_n = 0.2$, $\mu_p = -0.1$, $\sigma_n = 0.8$, $\sigma_p = 0.6$.
# What is the median of $\alpha$? Is $\mathbb E[\alpha] = \mathbb E[\alpha_n]/\mathbb E[\alpha_p]$?

# %%
def log_alpha_params(mu_n, mu_p, sigma_n, sigma_p):
    """(mean, standard deviation) of ln(alpha_n / alpha_p), given ln alpha_n ~ N(mu_n, sigma_n^2), ln alpha_p ~ N(mu_p, sigma_p^2)."""
    ### BEGIN SOLUTION
    return mu_n - mu_p, np.sqrt(sigma_n**2 + sigma_p**2)
    ### END SOLUTION


mu_n, mu_p, s_n, s_p = 0.2, -0.1, 0.8, 0.6
a_n = np.exp(rng.normal(mu_n, s_n, 1_000_000))
a_p = np.exp(rng.normal(mu_p, s_p, 1_000_000))
log_alpha = np.log(a_n / a_p)
mu_alpha, sigma_alpha = log_alpha_params(mu_n, mu_p, s_n, s_p)
pt.check("mean of ln(alpha)", mu_alpha, log_alpha.mean(), rtol=1e-2)
pt.check("std of ln(alpha)", sigma_alpha, log_alpha.std(), rtol=1e-2)

# %% [markdown]
# ### BEGIN SOLUTION
# $\ln\alpha = \ln\alpha_n - \ln\alpha_p$ is a difference of independent Gaussians: means subtract, variances add.
# The median of $\alpha$ is $e^{\mu_n-\mu_p} = e^{0.3}\approx 1.35$. No: $\mathbb E[\alpha] = \mathbb E[\alpha_n]\,\mathbb E[1/\alpha_p]
# = e^{\mu_n-\mu_p+(\sigma_n^2+\sigma_p^2)/2}$, which is larger than $\mathbb E[\alpha_n]/\mathbb E[\alpha_p] = e^{\mu_n-\mu_p+(\sigma_n^2-\sigma_p^2)/2}$.
# ### END SOLUTION

# %% [markdown]
# ## 2.4 Gaussian tails
#
# In Modules 4 and 5, failure happens when a Gaussian variable lands beyond some threshold: $\ln\alpha$ too large for the
# gate to regenerate, or a delay too long for the clock. We will need the standard normal density and CDF,
#
# $$ \varphi(z) = \frac{e^{-z^2/2}}{\sqrt{2\pi}}, \qquad \Phi(z) = \int_{-\infty}^z \varphi(t)\,dt, $$
#
# and the **upper tail** $\Phi(-z) = 1-\Phi(z)$ (`scipy.stats.norm.sf(z)`), together with its inverse
# $z = \Phi^{-1}(1-p)$ (`norm.isf(p)`): "how many standard deviations out do I need to go for probability $p$?"
#
# **Problem 2.6 [pen].** Integrate by parts ($\varphi'(t) = -t\varphi(t)$) to show that for large $z$
#
# $$ \Phi(-z) = \frac{\varphi(z)}{z}\left(1 - \frac{1}{z^2} + \frac{3}{z^4} - \dots\right). $$
#
# Take logs of the leading term and argue that $z \approx \sqrt{2\ln(1/p)}$ to leading order: the number of standard
# deviations you need grows only like the square root of the log of the inverse failure rate.

# %% [markdown]
# ### BEGIN SOLUTION
# $\Phi(-z) = \int_z^\infty \varphi(t)\,dt = \int_z^\infty \frac{1}{t}\,t\varphi(t)\,dt = \left[-\frac{\varphi(t)}{t}\right]_z^\infty -
# \int_z^\infty \frac{\varphi(t)}{t^2}dt = \frac{\varphi(z)}{z} - \int_z^\infty \frac{\varphi(t)}{t^2}dt$, and repeating the trick on
# the remainder generates the series. Then $\ln p \approx -z^2/2 - \ln(z\sqrt{2\pi})$, and the quadratic term dominates:
# $z \approx \sqrt{2\ln(1/p)}$.
# ### END SOLUTION

# %% [markdown]
# **Problem 2.7 [code].** Implement the one-term and two-term asymptotic approximations and plot their relative error
# against the exact tail for $z\in[1, 8]$. Then print a table of $z = \Phi^{-1}(1-p)$ for $p = 10^{-2}, 10^{-3}, \dots, 10^{-12}$
# alongside $\sqrt{2\ln(1/p)}$.

# %%
def tail_asymptotic(z, terms=1):
    """Asymptotic approximation to Phi(-z) with 1 or 2 terms of the series."""
    ### BEGIN SOLUTION
    z = np.asarray(z, float)
    series = 1.0 if terms == 1 else 1.0 - 1.0 / z**2
    return norm.pdf(z) / z * series
    ### END SOLUTION

z = np.linspace(1, 8, 200)
for terms in (1, 2):
    plt.semilogy(z, np.abs(tail_asymptotic(z, terms) / norm.sf(z) - 1), label=f"{terms} term(s)")
plt.xlabel("$z$"); plt.ylabel("relative error"); plt.legend(); plt.show()
pt.check("1-term asymptotic at z = 6", tail_asymptotic(6.0, 1), norm.sf(6.0), rtol=0.03)
pt.check("2-term asymptotic at z = 6", tail_asymptotic(6.0, 2), norm.sf(6.0), rtol=0.003)

print(f"{'p':>8} {'z exact':>8} {'sqrt(2 ln 1/p)':>15}")
for k in range(2, 13):
    p = 10.0**-k
    print(f"{p:8.0e} {norm.isf(p):8.2f} {np.sqrt(2 * np.log(1 / p)):15.2f}")

# %% [markdown]
# The table is worth memorizing roughly: $p=10^{-3}$ is about $3\sigma$, $p=10^{-6}$ about $4.8\sigma$, $p=10^{-9}$ about
# $6\sigma$, and $p=10^{-12}$ about $7\sigma$. Going from "fails once in a thousand" to "fails once in a trillion" only
# moves the threshold from 3 to 7 standard deviations. That is why the papers can trade large factors in error rate for
# modest changes in voltage.
#
# ## 2.5 Your first Monte Carlo with `project_ekv`
#
# Section 2 of `project_ekv/examples/tutorial.ipynb` discharges a capacitor $C$ through an NMOS (source and body at 0,
# gate at $V_g$), and shows that the drain voltage obeys
#
# $$ e^{V(t)}-1 = \left(e^{V_0}-1\right)e^{-Kt/C}, \qquad K = \alpha\,e^{V_g}, $$
#
# in the library's units ($V_T = C_0 = I_0 = 1$). Now we make $\alpha$ random.
#
# **Batching.** Every number you hand to `project_ekv` is wrapped in a `Parameter`. A `Parameter` built from an array of
# shape `(N,)` (with the default `base_shape=()`) means "run $N$ independent simulations, one per entry". All batched
# parameters in a circuit broadcast together under NumPy rules, so you can give one transistor $N$ random strengths and
# leave everything else scalar. One call then integrates all $N$ circuits in parallel in C++.
#
# **Problem 2.8 [pen].** Solve the closed form for the time $t_{1/2}$ at which $V$ falls to $V_0/2$. Show that
# $\ln t_{1/2} = \ln\!\left[C e^{-V_g}\ln\frac{e^{V_0}-1}{e^{V_0/2}-1}\right] - \ln\alpha$, so if $\ln\alpha\sim\mathcal N(\mu,\sigma^2)$
# then $t_{1/2}$ is log-normal with log-mean $\ln[\cdots]-\mu$ and the **same** $\sigma$.

# %% [markdown]
# ### BEGIN SOLUTION
# Setting $V = V_0/2$: $e^{-Kt/C} = \frac{e^{V_0/2}-1}{e^{V_0}-1}$, so $t_{1/2} = \frac{C}{\alpha e^{V_g}}\ln\frac{e^{V_0}-1}{e^{V_0/2}-1}$.
# Taking logs, $\ln t_{1/2}$ is a constant minus $\ln\alpha$; negating a Gaussian keeps its variance.
# ### END SOLUTION

# %% [markdown]
# **Problem 2.9 [code].** Write two functions:
#
# * `discharge_half_times(alpha, Vg, V0, C, ts)`: build the tutorial's discharge circuit with a *batch* of NMOS
#   strengths `alpha` (one simulation per entry, all in one `project_ekv` call), save the drain voltage at the times
#   `ts`, and return each run's $t_{1/2}$, measured with `pt.crossing_time`;
# * `predicted_log_mean(mu, Vg, V0, C)`: your Problem 2.8 prediction for the mean of $\ln t_{1/2}$ when
#   $\ln\alpha\sim\mathcal N(\mu,\sigma^2)$.
#
# The cell runs $N = 5000$ discharges with $\ln\alpha\sim\mathcal N(0, 1)$, $V_g = 4$, $V_0 = 4$, $C = 1$, checks the
# mean and spread of $\ln t_{1/2}$ against your prediction, and plots the histogram.

# %%
def discharge_half_times(alpha, Vg, V0, C, ts):
    """Batched project_ekv discharge: one run per entry of `alpha` (shape (N,)). Returns t_1/2 of each run, shape (N,)."""
    ### BEGIN SOLUTION
    s_node, d_node, g_node = ekv.Node("source"), ekv.Node("drain"), ekv.Node("gate")
    src = {ekv.VoltageSource([s_node]): P(0.0), ekv.VoltageSource([g_node]): P(Vg)}
    circuit = ekv.CompiledCircuit([ekv.NMOS(s_node, d_node, g_node, s_node, scale=P(alpha)),   # N strengths -> N runs
                                   ekv.Capacitor([d_node, s_node], P(C)), *src])
    q0 = ekv.voltages_to_charges(circuit, src, {d_node: P(V0)})
    save = ekv.VoltageSaveGroup(ts, [d_node])
    res = ekv.simulate(circuit, q0, ekv.InputSchedule([0.0, ts[-1]], src), [save], ekv.SolverSpec())
    V = res[save][..., 0]                   # shape (N, len(ts))
    return pt.crossing_time(ts, V, V0 / 2, rising=False)
    ### END SOLUTION


def predicted_log_mean(mu, Vg, V0, C):
    """Problem 2.8: mean of ln t_1/2 when ln(alpha) ~ N(mu, sigma^2)."""
    ### BEGIN SOLUTION
    return np.log(C * np.exp(-Vg) * np.log((np.exp(V0) - 1) / (np.exp(V0 / 2) - 1))) - mu
    ### END SOLUTION


N, mu_a, sigma_a = 5000, 0.0, 1.0
Vg, V0, C = 4.0, 4.0, 1.0
alpha = np.exp(rng.normal(mu_a, sigma_a, N))
ts = np.concatenate([[0.0], np.logspace(-5, 1, 600)])
t_half = discharge_half_times(alpha, Vg, V0, C, ts)
log_mean_pred = predicted_log_mean(mu_a, Vg, V0, C)

lt = np.log(t_half)
pt.check("every run crossed V0/2", np.isfinite(t_half).mean(), 1.0)
pt.check("mean of ln t_1/2", lt.mean(), log_mean_pred, rtol=0.01)
pt.check("std of ln t_1/2", lt.std(), sigma_a, rtol=0.03)
grid = np.linspace(lt.min(), lt.max(), 300)
plt.hist(lt, bins=60, density=True, alpha=0.5, label="project_ekv, N = 5000")
plt.plot(grid, norm.pdf(grid, log_mean_pred, sigma_a), "k", label="prediction")
plt.xlabel(r"$\ln t_{1/2}$  [time unit $C_0V_T/I_0$]"); plt.legend(); plt.show()

# %% [markdown]
# **Problem 2.10 [pen].** In the experiment above, the *median* discharge time is $e^{\text{log-mean}}$ but the *mean*
# discharge time is larger. By what factor? A clock must wait for the slowest of many gates, not the average one:
# what $t$ would you have to wait for 99.9% of these capacitors to be half-discharged? Express both as multiples of
# the median. (Module 5 builds a full theory of exactly this question.)

# %% [markdown]
# ### BEGIN SOLUTION
# Mean/median $= e^{\sigma^2/2} = e^{0.5}\approx1.65$. The 99.9th percentile is $e^{\sigma z}$ times the median with
# $z = \Phi^{-1}(0.999) = 3.09$: about $e^{3.09}\approx 22\times$ the median. The tail, not the mean, sets the clock.
# ### END SOLUTION

# %%
print("mean/median measured:", np.mean(t_half) / np.median(t_half), "| 99.9th pct / median measured:",
      np.quantile(t_half, 0.999) / np.median(t_half))

# %% [markdown]
# ## Summary
#
# * Threshold variation is Gaussian, and the exponential I–V curve turns it into a **log-normal** current with
#   $\sigma = \sigma_{V_{th}}/V_T$, of order 1 for small modern devices. Shrinking $\sigma$ by upsizing costs energy $\propto 1/\sigma^2$.
# * With the median fixed, variation raises **both** the mean current (leakier) and the mean inverse current (slower)
#   by $e^{\sigma^2/2}$. Their product $e^{\sigma^2}$ is the origin of the $\sigma^2$ in [RU] Eq. 6.
# * Ratios of independent log-normals are log-normal: $\ln\alpha\sim\mathcal N(\mu_n-\mu_p, \sigma_n^2+\sigma_p^2)$.
# * Gaussian tails: $\Phi(-z)\approx\varphi(z)/z$, and $z\approx\sqrt{2\ln(1/p)}$. Very rare failures are only a few
#   standard deviations away.
# * In `project_ekv`, a `Parameter` of shape `(N,)` runs $N$ simulations in one call.
#
# **Reading now:** [RU] main text, the paragraphs around Eqs. 1–3; [SD] main text, "Regeneration condition", Eqs. 7–8.
# Look at [RU] Eqs. 8–9 and find the $e^{\sigma^2}$ and $e^{-\sigma^2/2}$ you now understand.
