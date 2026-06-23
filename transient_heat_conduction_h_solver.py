"""
=============================================================================
TRANSIENT HEAT CONDUCTION SOLVER — Analytical First-Term Approximation
=============================================================================

PURPOSE
-------
Determine the convective heat transfer coefficient h from experimental
temperature-vs-time cooling data for three geometries:
  • Slab         (plane wall, characteristic length = half-thickness L)
  • Cylinder     (long solid cylinder, characteristic length = radius R)
  • Sphere       (solid sphere, characteristic length = radius R)

THEORY SUMMARY
--------------
Governing PDE (Cartesian for slab, cylindrical/spherical coordinates otherwise):

  Slab:     ∂²T/∂x²  = (1/α) ∂T/∂t
  Cylinder: (1/r) ∂/∂r (r ∂T/∂r) = (1/α) ∂T/∂t
  Sphere:   (1/r²) ∂/∂r (r² ∂T/∂r) = (1/α) ∂T/∂t

Boundary conditions (convection at surface):
  -k ∂T/∂n|_surface = h (T_surface - T_inf)

Initial condition:
  T(r or x, 0) = Ti  (uniform)

Dimensionless temperature:
  θ(t) = (T - T_inf) / (Ti - T_inf)

Dimensionless groups:
  Fo = α t / Lc²     (Fourier number — dimensionless time)
  Bi = h Lc / k      (Biot number)

EXACT SERIES SOLUTION:
  θ(centre, t) = Σ Aₙ exp(-λₙ² Fo)

FIRST-TERM APPROXIMATION (valid for Fo ≥ 0.2):
  θ_centre ≈ A₁ exp(-λ₁² Fo)

TRANSCENDENTAL EQUATIONS FOR λ₁
  Slab:     λ₁ tan(λ₁)   = Bi
  Cylinder: λ₁ J₁(λ₁) / J₀(λ₁) = Bi   →  equivalently  λ₁ J₁(λ₁) - Bi J₀(λ₁) = 0
  Sphere:   1 - λ₁ cot(λ₁) = Bi        →  equivalently  1 - λ₁ cos(λ₁)/sin(λ₁) = Bi

COEFFICIENT A₁ (first-term coefficient):
  Slab:     A₁ = 4 sin(λ₁) / (2λ₁ + sin(2λ₁))
  Cylinder: A₁ = 2 J₁(λ₁) / (λ₁ (J₀²(λ₁) + J₁²(λ₁)))
  Sphere:   A₁ = 4 (sin(λ₁) - λ₁ cos(λ₁)) / (2λ₁ - sin(2λ₁))

ALGORITHM TO EXTRACT h FROM EXPERIMENTAL DATA
----------------------------------------------
Step 1: Compute θ(t) = (T_centre(t) - T_inf) / (Ti - T_inf)
Step 2: Compute Fo(t) = α t / Lc²
Step 3: Restrict to Fo ≥ 0.2 (first-term valid region)
Step 4: Take ln(θ) — from the model: ln θ = ln(A₁) - λ₁² Fo
        So ln(θ) vs Fo should be linear with slope = -λ₁²
Step 5: Extract slope → λ₁² from linear regression of ln(θ) vs Fo
Step 6: Use λ₁² to solve the transcendental equation for Bi
        (numerical root-finding: given λ₁, solve for Bi)
Step 7: h = Bi * k / Lc

ALTERNATIVELY (preferred — no manual restriction needed):
Step 4b: Fit θ(t) = A₁(Bi) * exp(-λ₁(Bi)² * Fo)  directly with Bi as the
         single free parameter using nonlinear least squares.
         Both λ₁ and A₁ are functions of Bi via the transcendental equations.
"""

import numpy as np
from scipy.optimize import brentq, curve_fit
from scipy.special import j0, j1
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

# =============================================================================
# 1. TRANSCENDENTAL EQUATION SOLVERS — given Bi, find λ₁
# =============================================================================

def lambda1_slab(Bi, n_guess=50):
    """
    Solve λ tan(λ) = Bi for the first root λ₁ > 0.
    First root lies in (0, π/2).
    """
    def f(lam):
        return lam * np.tan(lam) - Bi
    # First root is in (0, π/2 - ε)
    lo, hi = 1e-9, np.pi / 2 - 1e-9
    return brentq(f, lo, hi)


def lambda1_cylinder(Bi):
    """
    Solve λ J₁(λ) / J₀(λ) = Bi for the first positive root λ₁.
    Equivalently: λ J₁(λ) - Bi J₀(λ) = 0
    First root lies in (0, first zero of J₀) ≈ (0, 2.4048).
    """
    def f(lam):
        return lam * j1(lam) - Bi * j0(lam)
    lo, hi = 1e-9, 2.4048 - 1e-9
    return brentq(f, lo, hi)


def lambda1_sphere(Bi):
    """
    Solve 1 - λ cot(λ) = Bi, i.e., λ cos(λ) - (1 - Bi) sin(λ) = 0
    Equivalently: 1 - λ/tan(λ) = Bi
    First root lies in (0, π - ε).
    """
    def f(lam):
        return lam / np.tan(lam) - (1.0 - Bi)
    lo, hi = 1e-9, np.pi - 1e-9
    return brentq(f, lo, hi)


# =============================================================================
# 2. INVERSE SOLVERS — given λ₁, find Bi
# =============================================================================

def Bi_from_lambda1_slab(lam1):
    """Given λ₁, return Bi = λ₁ tan(λ₁)."""
    return lam1 * np.tan(lam1)


def Bi_from_lambda1_cylinder(lam1):
    """Given λ₁, return Bi = λ₁ J₁(λ₁) / J₀(λ₁)."""
    return lam1 * j1(lam1) / j0(lam1)


def Bi_from_lambda1_sphere(lam1):
    """Given λ₁, return Bi = 1 - λ₁ cot(λ₁)."""
    return 1.0 - lam1 / np.tan(lam1)


# =============================================================================
# 3. COEFFICIENT A₁
# =============================================================================

def A1_slab(lam1):
    """A₁ = 4 sin(λ₁) / (2λ₁ + sin(2λ₁))"""
    return 4.0 * np.sin(lam1) / (2.0 * lam1 + np.sin(2.0 * lam1))


def A1_cylinder(lam1):
    """A₁ = 2 J₁(λ₁) / (λ₁ (J₀²(λ₁) + J₁²(λ₁)))"""
    return 2.0 * j1(lam1) / (lam1 * (j0(lam1)**2 + j1(lam1)**2))


def A1_sphere(lam1):
    """A₁ = 4 (sin(λ₁) - λ₁ cos(λ₁)) / (2λ₁ - sin(2λ₁))"""
    num = 4.0 * (np.sin(lam1) - lam1 * np.cos(lam1))
    den = 2.0 * lam1 - np.sin(2.0 * lam1)
    return num / den


# =============================================================================
# 4. FULL THETA MODEL — θ(Fo; Bi) for each geometry
# =============================================================================

def theta_model_slab(Fo, Bi):
    lam1 = lambda1_slab(Bi)
    A1   = A1_slab(lam1)
    return A1 * np.exp(-lam1**2 * Fo)


def theta_model_cylinder(Fo, Bi):
    lam1 = lambda1_cylinder(Bi)
    A1   = A1_cylinder(lam1)
    return A1 * np.exp(-lam1**2 * Fo)


def theta_model_sphere(Fo, Bi):
    lam1 = lambda1_sphere(Bi)
    A1   = A1_sphere(lam1)
    return A1 * np.exp(-lam1**2 * Fo)


# Dispatcher
_MODELS = {
    "slab":     theta_model_slab,
    "cylinder": theta_model_cylinder,
    "sphere":   theta_model_sphere,
}

_LAMBDA1 = {
    "slab":     lambda1_slab,
    "cylinder": lambda1_cylinder,
    "sphere":   lambda1_sphere,
}

_A1 = {
    "slab":     A1_slab,
    "cylinder": A1_cylinder,
    "sphere":   A1_sphere,
}

_Bi_FROM_LAM = {
    "slab":     Bi_from_lambda1_slab,
    "cylinder": Bi_from_lambda1_cylinder,
    "sphere":   Bi_from_lambda1_sphere,
}


# =============================================================================
# 5. MAIN SOLVER FUNCTION (single geometry)
# =============================================================================

def solve_h_single(
    t_data,         # array of time values [s]
    T_data,         # array of centre temperatures [°C or K]
    T_inf,          # ambient temperature [same units]
    Ti,             # initial uniform temperature [same units]
    Lc,             # characteristic length: half-thickness (slab) or radius (cyl/sphere) [m]
    k,              # thermal conductivity [W/(m·K)]
    alpha,          # thermal diffusivity [m²/s]
    geometry,       # "slab", "cylinder", or "sphere"
    Bi_bounds=(0.001, 100.0),
    Fo_min=0.2,     # restrict fitting to Fo >= Fo_min for first-term validity
    verbose=True,
    plot=True,
):
    """
    Determine h from experimental centre-temperature cooling data.

    Returns
    -------
    dict with keys: Bi, h, lambda1, A1, Fo_data, theta_data,
                    theta_fit, residuals, fit_params
    """
    geometry = geometry.lower()
    assert geometry in _MODELS, f"geometry must be one of {list(_MODELS.keys())}"

    t = np.asarray(t_data, dtype=float)
    T = np.asarray(T_data, dtype=float)

    # ---- Step 1: dimensionless temperature ----
    theta = (T - T_inf) / (Ti - T_inf)

    # ---- Step 2: Fourier number ----
    Fo = alpha * t / Lc**2

    # ---- Step 3: Filter Fo >= Fo_min ----
    mask = (Fo >= Fo_min) & (theta > 0.01)  # avoid log(negative) and near-zero noise
    Fo_fit    = Fo[mask]
    theta_fit = theta[mask]

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Geometry : {geometry.upper()}")
        print(f"  Lc       : {Lc:.4f} m")
        print(f"  k        : {k:.4f} W/(m·K)")
        print(f"  alpha    : {alpha:.3e} m²/s")
        print(f"  T_inf    : {T_inf:.2f}  Ti : {Ti:.2f}")
        print(f"  Data pts : {len(t)}  |  Fo≥{Fo_min} pts : {mask.sum()}")
        print(f"{'='*60}")

    # ---- Step 4a: Log-linear regression to get initial λ₁² estimate ----
    ln_theta = np.log(theta_fit)
    # Linear fit: ln θ = ln(A₁) - λ₁² Fo → slope = -λ₁²
    coeffs = np.polyfit(Fo_fit, ln_theta, 1)
    slope_fit  = coeffs[0]          # should be negative
    lambda1_sq_est = -slope_fit
    lambda1_est    = np.sqrt(max(lambda1_sq_est, 1e-9))

    if verbose:
        print(f"\n  [Log-linear regression]")
        print(f"  slope = {slope_fit:.4f}  →  λ₁² ≈ {lambda1_sq_est:.4f}  →  λ₁ ≈ {lambda1_est:.4f}")

    # From λ₁ estimate, get initial Bi guess
    try:
        Bi_init_from_regression = _Bi_FROM_LAM[geometry](lambda1_est)
        Bi_init_from_regression = np.clip(Bi_init_from_regression, Bi_bounds[0]+1e-6, Bi_bounds[1]-1e-6)
    except Exception:
        Bi_init_from_regression = 1.0

    if verbose:
        print(f"  Bi_init (from regression) ≈ {Bi_init_from_regression:.4f}")

    # ---- Step 4b: Nonlinear curve fit — Bi as the sole parameter ----
    model_func = _MODELS[geometry]

    def model_for_fit(Fo_arr, Bi):
        try:
            return np.array([model_func(fo, Bi) for fo in Fo_arr])
        except Exception:
            return np.full_like(Fo_arr, np.nan)

    try:
        popt, pcov = curve_fit(
            model_for_fit,
            Fo_fit,
            theta_fit,
            p0=[Bi_init_from_regression],
            bounds=(Bi_bounds[0], Bi_bounds[1]),
            maxfev=10000,
        )
        Bi_opt = float(popt[0])
        Bi_std = float(np.sqrt(pcov[0, 0])) if pcov[0, 0] >= 0 else np.nan
    except Exception as e:
        if verbose:
            print(f"  WARNING: curve_fit failed ({e}). Using regression estimate.")
        Bi_opt = Bi_init_from_regression
        Bi_std = np.nan

    # ---- Step 5: Derive results from Bi ----
    lam1  = _LAMBDA1[geometry](Bi_opt)
    a1    = _A1[geometry](lam1)
    h_opt = Bi_opt * k / Lc

    # Fitted theta over full Fo range
    theta_model_full = np.array([model_func(fo, Bi_opt) for fo in Fo])

    # Residuals on filtered data
    theta_fit_vals = np.array([model_func(fo, Bi_opt) for fo in Fo_fit])
    residuals = theta_fit - theta_fit_vals
    rmse = np.sqrt(np.mean(residuals**2))

    if verbose:
        print(f"\n  [Nonlinear fit result]")
        print(f"  Bi       = {Bi_opt:.4f}  ±  {Bi_std:.4f}" if not np.isnan(Bi_std) else f"  Bi       = {Bi_opt:.4f}")
        print(f"  λ₁       = {lam1:.4f} rad")
        print(f"  λ₁²      = {lam1**2:.4f}")
        print(f"  A₁       = {a1:.4f}")
        print(f"  h        = {h_opt:.4f} W/(m²·K)")
        print(f"  RMSE(θ)  = {rmse:.5f}")

    if plot:
        _plot_results(t, Fo, theta, Fo_fit, theta_fit, theta_model_full,
                      Bi_opt, lam1, a1, h_opt, geometry, Fo_min)

    return {
        "Bi":          Bi_opt,
        "Bi_std":      Bi_std,
        "h":           h_opt,
        "lambda1":     lam1,
        "A1":          a1,
        "Fo_data":     Fo,
        "theta_data":  theta,
        "theta_model": theta_model_full,
        "residuals":   residuals,
        "rmse":        rmse,
    }


# =============================================================================
# 6. PRODUCT SOLUTION — SHORT CYLINDER (slab × cylinder)
# =============================================================================

def theta_short_cylinder(Fo_slab, Bi_slab, Fo_cyl, Bi_cyl):
    """
    Product solution for a short cylinder (radius R, half-height L):
      θ_short_cyl(x, r, t) = θ_slab(x, t) × θ_infinite_cyl(r, t)

    At the geometric centre (x=0, r=0):
      θ = θ_slab_centre × θ_cyl_centre
    """
    th_s = theta_model_slab(Fo_slab, Bi_slab)
    th_c = theta_model_cylinder(Fo_cyl, Bi_cyl)
    return th_s * th_c


def solve_h_short_cylinder(
    t_data, T_data, T_inf, Ti,
    R, L,       # radius [m], half-height [m]
    k, alpha,
    verbose=True, plot=True,
):
    """
    Fit h for a short cylinder using the product solution.
    Assumes same h on all surfaces (top, bottom, curved).

    The product solution at the centre:
      θ(t) = A1_slab(Bi_s) exp(-λ1_s² Fo_s) × A1_cyl(Bi_c) exp(-λ1_c² Fo_c)

    Since the same h applies:
      Bi_slab = h L / k    (L = half-height)
      Bi_cyl  = h R / k    (R = radius)

    We fit a single h, computing both Bi values from it.
    """
    t = np.asarray(t_data, dtype=float)
    T = np.asarray(T_data, dtype=float)
    theta = (T - T_inf) / (Ti - T_inf)
    Fo_s  = alpha * t / L**2
    Fo_c  = alpha * t / R**2
    mask  = (Fo_s >= 0.2) & (theta > 0.01)

    def model(t_arr, h):
        Bi_s  = h * L / k
        Bi_c  = h * R / k
        Bi_s  = np.clip(Bi_s, 1e-4, 200)
        Bi_c  = np.clip(Bi_c, 1e-4, 200)
        Fo_sv = alpha * t_arr / L**2
        Fo_cv = alpha * t_arr / R**2
        return np.array([
            theta_short_cylinder(fs, Bi_s, fc, Bi_c)
            for fs, fc in zip(Fo_sv, Fo_cv)
        ])

    h_init = 10.0
    try:
        popt, pcov = curve_fit(model, t[mask], theta[mask], p0=[h_init],
                               bounds=(0.01, 5000), maxfev=20000)
        h_opt = float(popt[0])
        h_std = float(np.sqrt(pcov[0, 0])) if pcov[0, 0] >= 0 else np.nan
    except Exception as e:
        if verbose:
            print(f"  WARNING: {e}")
        h_opt = h_init
        h_std = np.nan

    Bi_s = h_opt * L / k
    Bi_c = h_opt * R / k
    theta_fit_full = model(t, h_opt)
    rmse = np.sqrt(np.mean((theta[mask] - model(t[mask], h_opt))**2))

    if verbose:
        print(f"\n  [Short Cylinder — Product Solution]")
        print(f"  h   = {h_opt:.4f} W/(m²·K)  ±  {h_std:.4f}" if not np.isnan(h_std) else f"  h = {h_opt:.4f}")
        print(f"  Bi_slab (L={L:.3f} m)     = {Bi_s:.4f}")
        print(f"  Bi_cyl  (R={R:.3f} m)     = {Bi_c:.4f}")
        print(f"  RMSE(θ) = {rmse:.5f}")

    return {"h": h_opt, "h_std": h_std, "Bi_slab": Bi_s, "Bi_cyl": Bi_c,
            "theta_data": theta, "theta_model": theta_fit_full, "rmse": rmse}


# =============================================================================
# 7. PRODUCT SOLUTION — CUBE (slab × slab × slab)
# =============================================================================

def solve_h_cube(
    t_data, T_data, T_inf, Ti,
    L,          # half-side length [m]
    k, alpha,
    verbose=True, plot=True,
):
    """
    Fit h for a cube using product of three identical slab solutions.
    At the geometric centre:
      θ(t) = [A1_slab(Bi) exp(-λ1² Fo)]³
    where Bi = h L / k and Fo = α t / L².
    """
    t = np.asarray(t_data, dtype=float)
    T = np.asarray(T_data, dtype=float)
    theta = (T - T_inf) / (Ti - T_inf)
    Fo    = alpha * t / L**2
    mask  = (Fo >= 0.2) & (theta > 0.01)

    def model(Fo_arr, Bi):
        th = np.array([theta_model_slab(fo, Bi) for fo in Fo_arr])
        return th**3  # product of three identical slabs

    Bi_init = 1.0
    try:
        popt, pcov = curve_fit(model, Fo[mask], theta[mask], p0=[Bi_init],
                               bounds=(1e-3, 200), maxfev=10000)
        Bi_opt = float(popt[0])
        Bi_std = float(np.sqrt(pcov[0, 0])) if pcov[0, 0] >= 0 else np.nan
    except Exception as e:
        if verbose:
            print(f"  WARNING: {e}")
        Bi_opt = Bi_init
        Bi_std = np.nan

    h_opt = Bi_opt * k / L
    lam1  = lambda1_slab(Bi_opt)
    theta_model_full = model(Fo, Bi_opt)
    rmse = np.sqrt(np.mean((theta[mask] - model(Fo[mask], Bi_opt))**2))

    if verbose:
        print(f"\n  [Cube — Product of Three Slabs]")
        print(f"  Bi   = {Bi_opt:.4f}")
        print(f"  λ₁   = {lam1:.4f} rad")
        print(f"  h    = {h_opt:.4f} W/(m²·K)")
        print(f"  RMSE = {rmse:.5f}")

    return {"Bi": Bi_opt, "h": h_opt, "lambda1": lam1,
            "theta_data": theta, "theta_model": theta_model_full, "rmse": rmse}


# =============================================================================
# 8. PLOTTING HELPER
# =============================================================================

def _plot_results(t, Fo, theta, Fo_fit, theta_fit, theta_model_full,
                  Bi, lam1, A1, h, geometry, Fo_min):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f"{geometry.upper()} — Analytical First-Term Solution\n"
        f"Bi = {Bi:.3f},  λ₁ = {lam1:.3f},  A₁ = {A1:.3f},  h = {h:.2f} W/(m²·K)",
        fontsize=12, fontweight="bold"
    )

    # Panel 1: θ vs time
    ax = axes[0]
    ax.plot(Fo, theta, "o", ms=4, color="steelblue", label="Measured θ", alpha=0.7)
    ax.plot(Fo, theta_model_full, "-", color="crimson", lw=2, label="Model fit")
    ax.axvline(Fo_min, ls="--", color="gray", lw=1, label=f"Fo = {Fo_min} (validity)")
    ax.set_xlabel("Fo = αt / Lc²", fontsize=11)
    ax.set_ylabel("θ = (T − T∞)/(Ti − T∞)", fontsize=11)
    ax.set_title("Dimensionless temperature vs Fo")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Panel 2: ln(θ) vs Fo (log-linear check)
    ax = axes[1]
    mask_pos = theta > 0
    ax.plot(Fo[mask_pos], np.log(theta[mask_pos]), "o", ms=4,
            color="steelblue", label="ln(θ) data", alpha=0.7)
    Fo_line  = np.linspace(max(Fo.min(), Fo_min), Fo.max(), 200)
    lnth_fit = np.log(A1) - lam1**2 * Fo_line
    ax.plot(Fo_line, lnth_fit, "-", color="crimson", lw=2,
            label=f"Model: slope = −λ₁² = −{lam1**2:.3f}")
    ax.axvline(Fo_min, ls="--", color="gray", lw=1)
    ax.set_xlabel("Fo", fontsize=11)
    ax.set_ylabel("ln(θ)", fontsize=11)
    ax.set_title("Log-linear fit (slope → λ₁²)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Panel 3: Residuals
    ax = axes[2]
    Fo_fit_plot   = Fo[Fo >= Fo_min]
    theta_model_f = np.array([_MODELS[geometry.lower()](fo, Bi) for fo in Fo_fit_plot])
    theta_data_f  = theta[Fo >= Fo_min]
    residuals     = theta_data_f - theta_model_f
    ax.plot(Fo_fit_plot, residuals, "o", ms=4, color="darkorange", alpha=0.7)
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("Fo", fontsize=11)
    ax.set_ylabel("θ_measured − θ_model", fontsize=11)
    ax.set_title(f"Residuals  (RMSE = {np.sqrt(np.mean(residuals**2)):.4f})")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"/mnt/user-data/outputs/transient_fit_{geometry.lower()}.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  Plot saved: transient_fit_{geometry.lower()}.png")


# =============================================================================
# 9. DEMONSTRATION WITH SYNTHETIC DATA
# =============================================================================

def generate_synthetic_data(geometry, h_true, k, alpha, Lc, Ti, T_inf,
                             t_max=600, n_pts=60, noise_std=0.5, seed=42):
    """Generate noisy synthetic centre-temperature data for testing."""
    rng = np.random.default_rng(seed)
    t   = np.linspace(5, t_max, n_pts)
    Bi  = h_true * Lc / k
    Fo  = alpha * t / Lc**2
    theta_clean = np.array([_MODELS[geometry](fo, Bi) for fo in Fo])
    T_clean     = T_inf + theta_clean * (Ti - T_inf)
    noise       = rng.normal(0, noise_std, size=len(t))
    T_noisy     = T_clean + noise
    return t, T_noisy


def run_demo():
    print("\n" + "=" * 65)
    print("  DEMO: Analytical Transient Conduction h-Solver")
    print("=" * 65)

    # --- Material: stainless steel ---
    k     = 15.0    # W/(m·K)
    alpha = 3.9e-6  # m²/s
    Ti    = 200.0   # °C
    T_inf = 25.0    # °C

    # ----------------------------------------------------------------
    # CASE 1: Sphere  (R = 0.03 m, h_true = 40 W/m²K)
    # ----------------------------------------------------------------
    print("\n--- CASE 1: SPHERE ---")
    Lc     = 0.03   # radius
    h_true = 40.0
    t, T   = generate_synthetic_data("sphere", h_true, k, alpha, Lc, Ti, T_inf,
                                      t_max=800, noise_std=0.4)
    res_sphere = solve_h_single(t, T, T_inf, Ti, Lc, k, alpha, "sphere",
                                 verbose=True, plot=True)
    print(f"  True h = {h_true:.2f}  |  Recovered h = {res_sphere['h']:.2f}  "
          f"|  Error = {100*abs(res_sphere['h']-h_true)/h_true:.1f}%")

    # ----------------------------------------------------------------
    # CASE 2: Long Cylinder  (R = 0.02 m, h_true = 30 W/m²K)
    # ----------------------------------------------------------------
    print("\n--- CASE 2: LONG CYLINDER ---")
    Lc     = 0.02
    h_true = 30.0
    t, T   = generate_synthetic_data("cylinder", h_true, k, alpha, Lc, Ti, T_inf,
                                      t_max=900, noise_std=0.4)
    res_cyl = solve_h_single(t, T, T_inf, Ti, Lc, k, alpha, "cylinder",
                              verbose=True, plot=True)
    print(f"  True h = {h_true:.2f}  |  Recovered h = {res_cyl['h']:.2f}  "
          f"|  Error = {100*abs(res_cyl['h']-h_true)/h_true:.1f}%")

    # ----------------------------------------------------------------
    # CASE 3: Slab  (L = 0.025 m half-thickness, h_true = 25 W/m²K)
    # ----------------------------------------------------------------
    print("\n--- CASE 3: SLAB (PLANE WALL) ---")
    Lc     = 0.025
    h_true = 25.0
    t, T   = generate_synthetic_data("slab", h_true, k, alpha, Lc, Ti, T_inf,
                                      t_max=1200, noise_std=0.4)
    res_slab = solve_h_single(t, T, T_inf, Ti, Lc, k, alpha, "slab",
                               verbose=True, plot=True)
    print(f"  True h = {h_true:.2f}  |  Recovered h = {res_slab['h']:.2f}  "
          f"|  Error = {100*abs(res_slab['h']-h_true)/h_true:.1f}%")

    # ----------------------------------------------------------------
    # CASE 4: Cube  (L = 0.02 m half-side, h_true = 20 W/m²K)
    # ----------------------------------------------------------------
    print("\n--- CASE 4: CUBE (Product of 3 Slabs) ---")
    Lc     = 0.02
    h_true = 20.0
    # For a cube, theta_centre = theta_slab^3
    # Generate data accordingly
    k_cu = 15.0; alpha_cu = 3.9e-6
    Bi_t = h_true * Lc / k_cu
    Fo_t = alpha_cu * np.linspace(5, 1200, 60) / Lc**2
    theta_t = np.array([theta_model_slab(fo, Bi_t) for fo in Fo_t])**3
    T_cube  = T_inf + theta_t * (Ti - T_inf) + np.random.default_rng(1).normal(0, 0.4, 60)
    t_cube  = np.linspace(5, 1200, 60)
    res_cube = solve_h_cube(t_cube, T_cube, T_inf, Ti, Lc, k_cu, alpha_cu,
                             verbose=True, plot=False)
    print(f"  True h = {h_true:.2f}  |  Recovered h = {res_cube['h']:.2f}  "
          f"|  Error = {100*abs(res_cube['h']-h_true)/h_true:.1f}%")

    # ----------------------------------------------------------------
    # CASE 5: Short Cylinder  (R=0.02 m, L=0.03 m, h=35 W/m²K)
    # ----------------------------------------------------------------
    print("\n--- CASE 5: SHORT CYLINDER (Product Solution) ---")
    R = 0.02; L_sc = 0.03; h_true = 35.0
    Bi_s = h_true * L_sc / k; Bi_c = h_true * R / k
    t_sc = np.linspace(5, 800, 60)
    Fo_s_arr = alpha * t_sc / L_sc**2
    Fo_c_arr = alpha * t_sc / R**2
    theta_sc = np.array([
        theta_short_cylinder(fs, Bi_s, fc, Bi_c)
        for fs, fc in zip(Fo_s_arr, Fo_c_arr)
    ])
    T_sc = T_inf + theta_sc * (Ti - T_inf) + np.random.default_rng(2).normal(0, 0.4, 60)
    res_sc = solve_h_short_cylinder(t_sc, T_sc, T_inf, Ti, R, L_sc, k, alpha,
                                     verbose=True, plot=False)
    print(f"  True h = {h_true:.2f}  |  Recovered h = {res_sc['h']:.2f}  "
          f"|  Error = {100*abs(res_sc['h']-h_true)/h_true:.1f}%")

    print("\n" + "=" * 65)
    print("  ALL DEMO CASES COMPLETE")
    print("=" * 65)


# =============================================================================
# 10. USAGE WITH REAL DATA (template)
# =============================================================================

def solve_from_real_data_example():
    """
    Template: replace the arrays below with your actual experimental data.
    """
    # ---- FILL IN YOUR DATA HERE ----
    t_exp = np.array([0, 30, 60, 90, 120, 180, 240, 300, 360, 420, 480, 540, 600])  # [s]
    T_exp = np.array([200, 175, 152, 132, 115, 88, 68, 54, 43, 35, 30, 27, 26])    # [°C]

    T_inf = 25.0   # ambient [°C]
    Ti    = 200.0  # initial temperature [°C]
    Lc    = 0.03   # characteristic length [m] — radius for sphere/cylinder, half-thickness for slab
    k     = 15.0   # thermal conductivity [W/(m·K)]
    alpha = 3.9e-6 # thermal diffusivity [m²/s]
    geometry = "sphere"  # or "cylinder" or "slab"
    # ---------------------------------

    result = solve_h_single(
        t_exp, T_exp, T_inf, Ti, Lc, k, alpha, geometry,
        verbose=True, plot=True,
    )
    return result


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    run_demo()
    # Uncomment to test with your own data:
    # solve_from_real_data_example()
