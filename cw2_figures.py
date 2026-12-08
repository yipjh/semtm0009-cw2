import os
import numpy as np
import matplotlib.pyplot as plt
from cw2_model import *

# settings
if not os.path.exists("figures"):
    os.mkdir("figures")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

params = class_params(3)  # my case is class 3 model
rest = find_equilibria(params)[0]
# print(find_equilibria(params))
start = [rest["V"], rest["w"]]
T_ON = 50.0  # the current step turns on at 50 ms -> off at 450 ms
T_OFF = 450.0
T_END = 500.0


I_step = 0.0  # size of the current step which is set before each simulation


def step_current(t):
    # the current is I_step while the step is on and 0 the rest of the time
    if t >= T_ON and t < T_OFF:
        return I_step
    return 0.0


def n_spikes(V):
    # counts a spike every time V goes up through 0 mV
    count = 0
    for k in range(len(V) - 1):
        if V[k] < 0 and V[k + 1] >= 0:
            count = count + 1
    return count


def late_range(I, y0, t_end, t_cut):
    # like the brute force scan from practical 1// simulate for a long time > throw away the start > take the min and max of V
    times = np.linspace(0, t_end, int(t_end * 40) + 1)  # 40 points per ms
    sol = simulate_visible(prescott, y0, (0, t_end), {**params, "I_stim": I}, times)
    late = sol.t > t_cut
    V_late = sol.y[0, late]
    return V_late.min(), V_late.max(), sol.y[:, late]


# rheobase for the single spike = bisection between 40 and 70
def spikes_from_rest(I):
    times = np.linspace(0, 300, 6001)
    sol = simulate_visible(prescott, start, (0, 300), {**params, "I_stim": I}, times)
    return n_spikes(sol.y[0])


lo = 40
hi = 70
for i in range(30):
    mid = 0.5 * (lo + hi)
    if spikes_from_rest(mid) > 0:
        hi = mid
    else:
        lo = mid
rheo = hi

# Hopf point + where the trace of the Jacobian changes sign along the branch of equilibria (every 20th point of a fine grid)
V_branch = np.linspace(-80, -20, 60001)[::20]
traces = []
for v in V_branch:
    traces.append(np.trace(numerical_jacobian_visible(prescott, [v, w_inf(v, params)], params)))
traces = np.array(traces)
for k in range(len(traces) - 1):
    if traces[k] * traces[k + 1] < 0:  # the trace changes sign between k and k+1
        break
V_hopf = V_branch[k]
I_hopf = I_steady(V_hopf, params)
J_h = numerical_jacobian_visible(prescott, [V_hopf, w_inf(V_hopf, params)], params)
omega = np.sqrt(np.linalg.det(J_h))  # at the Hopf point the eigenvalues are +-i*omega, and det(J) = omega^2
hopf_period = 2 * np.pi / omega

# figure 1 in the report w/ V and w for four different step sizes
# Is = [45, 65, 89, 100, 120]
Is = [45, 65, 89, 100]
labels = ["below rheobase", "single spike (QSC)", "subthreshold oscillation", "repetitive spiking"]
times = np.linspace(0, T_END, 10001)
fig, axs = plt.subplots(len(Is), 1, figsize=(6.3, 6.4), sharex=True)
spk = {}
for i in range(len(Is)):
    ax = axs[i]
    I = Is[i]
    I_step = I
    sol = simulate_visible(prescott, start, (0, T_END), {**params, "I_stim": step_current}, times)
    spk[I] = n_spikes(sol.y[0])
    ax.plot(sol.t, sol.y[0], color="C0", lw=1)
    ax.set_ylabel("V (mV)")
    ax2 = ax.twinx()  # w goes on a second y axis// why?different scale
    ax2.plot(sol.t, sol.y[1], color="C3", lw=0.9, alpha=0.8)
    ax2.set_ylabel("w", color="C3")
    ax2.set_ylim(-0.02, 0.6)
    ax2.spines["top"].set_visible(False)
    ax.axvspan(T_ON, T_OFF, color="0.92", zorder=0)
    ax.set_title(r"$I_{stim} = " + str(I) + r"\ \mu$A/cm$^2$: " + labels[i], fontsize=9, loc="left")
    ax.set_ylim(-80, 30)
axs[-1].set_xlabel("t (ms)")
fig.tight_layout()
fig.savefig("figures/fig1_timecourses.png", dpi=220)
plt.close(fig)


# figure 3 in the report w/ the phase planes (the file is called fig2 because I made it before i moved the figures around in the report)
def spike_map(I, Vg, wg):
    # runs the model from every point on a grid of starting points and marks the ones where V goes above 0 (a spike)
    VV_start, WW_start = np.meshgrid(Vg, wg)
    hit = np.zeros(VV_start.shape)
    p = {**params, "I_stim": I}
    for index in np.ndindex(VV_start.shape):
        sol = simulate_visible(prescott, [VV_start[index], WW_start[index]], (0, 60), p, np.linspace(0, 60, 601))
        if sol.y[0].max() > 0:
            hit[index] = 1
    return hit


V_BOUNDS, W_BOUNDS = (-80, 30), (-0.02, 0.5)
Vline = np.linspace(-80, 30, 600)
VV, WW = state_grid_visible(V_BOUNDS, W_BOUNDS)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))

# (a) I = 65, the single spike
ax = axs[0]
I = 65
p = {**params, "I_stim": I}
dV, dW = vector_field_visible(prescott, p, VV, WW)
draw_direction_field(ax, VV, WW, dV, dW, np.ptp(V_BOUNDS), np.ptp(W_BOUNDS), color="0.75")
ax.plot(Vline, v_nullcline(Vline, params), color="C3", lw=1.3, label=r"$V$-nullcline, $I=0$")
ax.plot(Vline, v_nullcline(Vline, p), color="C0", lw=1.3, label=r"$V$-nullcline, $I=" + str(I) + "$")
ax.plot(Vline, w_nullcline(Vline, params), color="0.4", lw=1.3, label=r"$w$-nullcline")
V_sep = np.linspace(-80, -20, 60)
w_sep = np.linspace(-0.02, 0.25, 55)
hit = spike_map(I, V_sep, w_sep)
# print(hit.sum(), "of", hit.size, "starting points spike")
# the quasi-separatrix is edge between the spiking and non-spiking starting points so its the 0.5 contour of hit (!!numerical nullclines practical 1)
ax.contour(V_sep, w_sep, hit, levels=[0.5], colors="k", linestyles=":", linewidths=1.2)
ax.plot([], [], "k:", label=r"quasi-separatrix, $I=65$")
sol = simulate_visible(prescott, start, (0, 150), p, np.linspace(0, 150, 3001))
ax.plot(sol.y[0], sol.y[1], "k", lw=1.1, label="trajectory from rest")
fp0 = find_equilibria(params)[0]
fpI = find_equilibria(p)[0]
ax.plot(fp0["V"], fp0["w"], "o", color="C3", ms=5)
ax.plot(fpI["V"], fpI["w"], "o", color="C0", ms=5)
ax.set_xlim(*V_BOUNDS)
ax.set_ylim(*W_BOUNDS)
ax.set_xlabel("V (mV)")
ax.set_ylabel("w")
ax.set_title(r"(a) single spike, $I_{stim}=" + str(I) + "$", fontsize=9, loc="left")
ax.legend(fontsize=6.5, frameon=False, loc="upper left")

# (b) I = 100, repetitive spiking
ax = axs[1]
I = 100
p = {**params, "I_stim": I}
dV, dW = vector_field_visible(prescott, p, VV, WW)
draw_direction_field(ax, VV, WW, dV, dW, np.ptp(V_BOUNDS), np.ptp(W_BOUNDS), color="0.75")
ax.plot(Vline, v_nullcline(Vline, p), color="C0", lw=1.3, label=r"$V$-nullcline, $I=" + str(I) + "$")
ax.plot(Vline, w_nullcline(Vline, params), color="0.4", lw=1.3, label=r"$w$-nullcline")
lo, hi, y_late = late_range(I, start, 2000, 1960)
ax.plot(y_late[0], y_late[1], "k", lw=1.2, label="stable limit cycle")
fpI = find_equilibria(p)[0]
ax.plot(fpI["V"], fpI["w"], "o", mfc="white", mec="C0", ms=5, label="unstable fixed point")
ax.set_xlim(*V_BOUNDS)
ax.set_ylim(*W_BOUNDS)
ax.set_xlabel("V (mV)")
ax.set_ylabel("w")
ax.set_title(r"(b) repetitive spiking, $I_{stim}=" + str(I) + "$", fontsize=9, loc="left")
ax.legend(fontsize=6.5, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig("figures/fig2_phaseplane.png", dpi=220)
plt.close(fig)
print("figures 1 and 2 done")

# figure 4 in the report w/ the bifurcation diagram in I_stim (file fig3)
# the branch of equilibria by using V as the parameter since I_steady(V) gives the current
Vfp = np.linspace(-75, 0, 4000)
Ifp = I_steady(Vfp, params)
stab = []
for v in Vfp:
    eigs = np.linalg.eigvals(numerical_jacobian_visible(prescott, [v, w_inf(v, params)], params))
    stab.append(np.all(eigs.real < 0))
stab = np.array(stab)

# limit cycles then sweeping up starting next to the equilibrium and down from a spiking state
# fine grid near the Hopf point (86 to 98) = change quickly // coarser one after that up to 200
I_fine = np.arange(86.0, 98.01, 0.25)
I_coarse = np.arange(100.0, 200.01, 4.0)
scan_currents = np.concatenate([I_fine, I_coarse])
cyc_small = []
cyc_large = []
for I in scan_currents:
    fp = find_equilibria({**params, "I_stim": I})[0]
    lo, hi, y_late = late_range(I, [fp["V"] + 0.5, fp["w"]], 1500, 1000)
    # print(I, lo, hi)
    if hi - lo > 0.2:  # if V still moves by more than 0.2 mV at the end > its on a cycle
        if hi > 0:
            cyc_large.append((I, lo, hi))  # goes above 0 mV so it is spiking
        else:
            cyc_small.append((I, lo, hi))  # the small oscillations around the equilibrium

sol = simulate_visible(prescott, start, (0, 500), {**params, "I_stim": 150.0}, np.linspace(0, 500, 5001))
y_down = [sol.y[0][-1], sol.y[1][-1]]
for I in scan_currents[::-1]:
    # each run starts from where the last one ended > it stays on the spiking cycle for as long as it exists
    lo, hi, y_late = late_range(I, y_down, 1500, 1000)
    y_down = [y_late[0][-1], y_late[1][-1]]
    if hi - lo > 0.2 and hi > 0:
        cyc_large.append((I, lo, hi))
    if hi < 0:
        break
cyc_large = sorted(set(cyc_large))  # some currents get found on both sweeps so this removes dupes

# checking the Hopf period against the simulation -> by timing the small oscillations just past the Hopf point at I = 88
fp = find_equilibria({**params, "I_stim": 88.0})[0]
sol = simulate_visible(prescott, [fp["V"] + 0.5, fp["w"]], (0, 3000), {**params, "I_stim": 88.0}, np.linspace(0, 3000, 300001))
V_end = sol.y[0][sol.t > 2500]
t_end = sol.t[sol.t > 2500]
V_avg = V_end.mean()
ups = []  # times V goes up through its average
for k in range(len(V_end) - 1):
    if V_end[k] < V_avg and V_end[k + 1] >= V_avg:
        ups.append(k)
sim_period = np.mean(np.diff(t_end[ups]))
cyc_small = sorted(set(cyc_small))
print("sweeps done", len(cyc_small), len(cyc_large))

fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.4))

# (a) the whole range of currents
ax = axs[0]
ax.axvspan(rheo, I_hopf, color="0.9", zorder=0, label="single spike via QSC (from rest)")
m = Ifp <= 200
ax.plot(Ifp[stab & m], Vfp[stab & m], color="C0", lw=1.6, label="stable fixed point")
ax.plot(Ifp[~stab & m], Vfp[~stab & m], color="C0", lw=1.2, ls="--", label="unstable fixed point")
if len(cyc_small) > 0:
    a = np.array(cyc_small)
    ax.plot(a[:, 0], a[:, 2], ".", color="C2", ms=3, label="stable small cycle (max/min)")
    ax.plot(a[:, 0], a[:, 1], ".", color="C2", ms=3)
if len(cyc_large) > 0:
    a = np.array(cyc_large)
    ax.plot(a[:, 0], a[:, 2], ".", color="C1", ms=3, label="stable spiking cycle (max/min)")
    ax.plot(a[:, 0], a[:, 1], ".", color="C1", ms=3)
ax.plot(I_hopf, V_hopf, "k*", ms=8, label=r"Hopf, $I\approx" + str(round(I_hopf, 1)) + "$")
ax.set_xlim(0, 200)
ax.set_ylim(-80, 30)
ax.set_xlabel(r"$I_{stim}$ ($\mu$A/cm$^2$)")
ax.set_ylabel("V (mV)")
ax.set_title("(a) all currents", fontsize=9, loc="left")
ax.legend(fontsize=6, frameon=False, loc="upper left")

# (b) zoomed in on the Hopf point and the bistable window
ax = axs[1]
ax.axvspan(rheo, I_hopf, color="0.9", zorder=0)
mm = (Ifp > 84) & (Ifp < 98)
ax.plot(Ifp[stab & mm], Vfp[stab & mm], color="C0", lw=1.6)
ax.plot(Ifp[~stab & mm], Vfp[~stab & mm], color="C0", lw=1.2, ls="--")
zoom_small = []
for c in cyc_small:
    if c[0] > 84 and c[0] < 98:
        zoom_small.append(c)
zoom_large = []
for c in cyc_large:
    if c[0] > 84 and c[0] < 98:
        zoom_large.append(c)
if len(zoom_small) > 0:
    a = np.array(zoom_small)
    ax.plot(a[:, 0], a[:, 2], ".", color="C2", ms=4)
    ax.plot(a[:, 0], a[:, 1], ".", color="C2", ms=4)
if len(zoom_large) > 0:
    a = np.array(zoom_large)
    ax.plot(a[:, 0], a[:, 2], ".", color="C1", ms=4)
    ax.plot(a[:, 0], a[:, 1], ".", color="C1", ms=4)
ax.plot(I_hopf, V_hopf, "k*", ms=8)
ax.set_xlim(84, 98)
ax.set_ylim(-80, 30)
ax.set_xlabel(r"$I_{stim}$ ($\mu$A/cm$^2$)")
ax.set_ylabel("V (mV)")
ax.set_title("(b) zoomed in on the Hopf point", fontsize=9, loc="left")
fig.tight_layout()
fig.savefig("figures/fig3_bifurcation.png", dpi=220)
plt.close(fig)

# figure 2 in the report w/ comparing the three classes (file fig4)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
Iscan = np.arange(0, 151, 5)
for cls, col in ((1, "C2"), (2, "C1"), (3, "C0")):
    pc = class_params(cls)
    r0 = find_equilibria(pc)[0]  # each class has its own resting state
    counts = []
    for I in Iscan:
        I_step = I
        sol = simulate_visible(prescott, [r0["V"], r0["w"]], (0, T_END), {**pc, "I_stim": step_current},
                               np.linspace(0, T_END, 5001), max_step=0.2)
        counts.append(n_spikes(sol.y[0]))
    axs[0].plot(Iscan, counts, "o-", color=col, ms=3, label="class " + str(cls) + r" ($\beta_w=" + str(int(pc["beta_w"])) + "$ mV)")
    I_step = 80
    sol = simulate_visible(prescott, [r0["V"], r0["w"]], (0, T_END), {**pc, "I_stim": step_current}, times)
    off = (3 - cls) * 110  # shifts the traces up so they do not overlap
    axs[1].plot(sol.t, sol.y[0] + off, color=col, lw=0.9)
    axs[1].text(41, off - 62, f"class {cls}", color=col, fontsize=8)
axs[0].set_xlabel(r"$I_{stim}$ ($\mu$A/cm$^2$)")
axs[0].set_ylabel("spikes in 400 ms step")
axs[0].legend(fontsize=7, frameon=False)
axs[1].axvspan(T_ON, T_OFF, color="0.92", zorder=0)
axs[1].set_xlim(40, 160)
axs[1].set_yticks([])
axs[1].set_xlabel("t (ms)")
axs[1].set_ylabel("V (traces offset by 110 mV)")
axs[1].set_title(r"$I_{stim}=80$, stimulus on at 50 ms", fontsize=9, loc="left")
fig.tight_layout()
fig.savefig("figures/fig4_classes.png", dpi=220)
plt.close(fig)
# plt.show()

# numbers for the report
print("resting state V =", rest["V"], "w =", rest["w"], "eigenvalues", rest["eig"])
print("rheobase for the single spike =", rheo)
print("Hopf at I =", I_hopf, "V =", V_hopf, "period from eigenvalues =", hopf_period, "ms, simulated period at I = 88 =", sim_period, "ms")
print("spikes in the 400 ms step:", spk)
print("spiking cycle from I =", cyc_large[0][0], "small cycle up to I =", cyc_small[-1][0])  # both lists are sorted by I
print("figures saved in the figures folder")
