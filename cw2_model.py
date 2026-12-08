import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# the 2D model from prescott
# units are V in mV // t in ms // I in uA/cm^2 // g in mS/cm^2 // C in uF/cm^2
PARAMS = dict(C=2.0, g_fast=20.0, g_slow=20.0, g_leak=2.0,
              E_Na=50.0, E_K=-100.0, E_leak=-70.0,
              beta_m=-1.2, gamma_m=18.0, beta_w=-21.0, gamma_w=10.0,
              phi_w=0.15, I_stim=0.0)

# the three classes only differ in beta_w (Hodgkin's classes from week 8 lecture?)
BETA_W = {1: 0.0, 2: -13.0, 3: -21.0}


def class_params(cls):
    # copy of PARAMS with beta_w set for classes 1-3 (my case is class 3)
    return {**PARAMS, "beta_w": BETA_W[cls]}


def m_inf(V, params):
    return 0.5 * (1 + np.tanh((V - params["beta_m"]) / params["gamma_m"]))


def w_inf(V, params):
    return 0.5 * (1 + np.tanh((V - params["beta_w"]) / params["gamma_w"]))


def tau_w(V, params):
    return 1.0 / np.cosh((V - params["beta_w"]) / (2 * params["gamma_w"]))


def currents(V, w, params):
    # each current - conductance x gate x driving force
    I_fast = params["g_fast"] * m_inf(V, params) * (V - params["E_Na"])
    I_slow = params["g_slow"] * w * (V - params["E_K"])
    I_leak = params["g_leak"] * (V - params["E_leak"])
    return I_fast, I_slow, I_leak


def prescott(t, state, params):
    # right hand side takes [V, w] and returns [dV/dt, dw/dt]
    V, w = state
    I = params["I_stim"]
    if callable(I):
        I = I(t)  # for the current steps I_stim is a function of time
    I_fast, I_slow, I_leak = currents(V, w, params)
    dV_dt = (I - I_fast - I_slow - I_leak) / params["C"]
    dw_dt = params["phi_w"] * (w_inf(V, params) - w) / tau_w(V, params)
    return np.array([dV_dt, dw_dt])


def simulate_visible(model, initial_state, t_span, params, t_eval, max_step=0.05):
    # simulate_visible from practical 1, I added max_step so the solver cant step over the start of spike
    result = solve_ivp(lambda t, y: model(t, y, params), t_span,
                       np.asarray(initial_state, float), t_eval=t_eval,
                       method="LSODA", max_step=max_step, rtol=1e-8, atol=1e-10)
    if not result.success:
        raise RuntimeError(result.message)
    return result


# phase plane helpers from [ractical 1
def state_grid_visible(v_bounds, w_bounds, nv=22, nw=18):
    V = np.linspace(*v_bounds, nv); w = np.linspace(*w_bounds, nw)
    return np.meshgrid(V, w)


def vector_field_visible(model, params, VV, WW):
    dV = np.empty_like(VV); dw = np.empty_like(WW)
    for index in np.ndindex(VV.shape):
        dV[index], dw[index] = model(0.0, [VV[index], WW[index]], params)
    return dV, dw


def draw_direction_field(axis, XX, YY, dX, dY, x_span, y_span, arrow_length=0.035, **style):
    # each rate is divided by its axis span so the arrows point the way the flow looks on the plot
    dx_display = dX / x_span
    dy_display = dY / y_span
    norm = np.maximum(np.hypot(dx_display, dy_display), 1e-12)
    axis.quiver(XX, YY,
                arrow_length * x_span * dx_display / norm,
                arrow_length * y_span * dy_display / norm,
                angles="xy", scale_units="xy", scale=1, **style)


def v_nullcline(V, params):
    # w where dV/dt = 0, found by solving the voltage equation for w
    I_fast = params["g_fast"] * m_inf(V, params) * (V - params["E_Na"])
    I_leak = params["g_leak"] * (V - params["E_leak"])
    return (params["I_stim"] - I_fast - I_leak) / (params["g_slow"] * (V - params["E_K"]))


def w_nullcline(V, params):
    return w_inf(V, params)


# equilibria and stability
def I_steady(V, params):
    # at an equilibrium w = w_inf(V), so this is the current needed for V to be an equilibrium
    I_fast, I_slow, I_leak = currents(V, w_inf(V, params), params)
    return I_fast + I_slow + I_leak


def numerical_jacobian_visible(model, state, params, relative_step=1e-6):
    # central differences. one column at a time - practical 1
    state = np.asarray(state, float); jac = np.empty((state.size, state.size))
    for column in range(state.size):
        h = relative_step*max(1.0, abs(state[column])); delta = np.zeros_like(state); delta[column] = h
        jac[:, column] = (model(0, state+delta, params)-model(0, state-delta, params))/(2*h)
    return jac


def find_equilibria(params):
    # I_steady(V) gives current so look for sign changes of I_steady(V) - I_stim on a fine grid of V and use brentq on each one
    V_grid = np.linspace(-100, 50, 30001)
    g = I_steady(V_grid, params) - params["I_stim"]
    found = []
    for k in range(len(V_grid) - 1):
        if g[k] * g[k + 1] < 0:
            V = brentq(lambda v: I_steady(v, params) - params["I_stim"], V_grid[k], V_grid[k + 1])
            w = w_inf(V, params)
            eigs = np.linalg.eigvals(numerical_jacobian_visible(prescott, [V, w], params))
            found.append({"V": V, "w": w, "eig": eigs, "stable": np.all(eigs.real < 0)})
    return found
