import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags
from scipy.optimize import curve_fit

def simulate_beam_for_threshold(tau, mu, T_end=15.0, dt=0.001):
    """
    Simulates the beam equation to check for stability.
    Returns: True if stable, False if unstable.
    """
    L = np.pi
    nx = 20
    dx = L / (nx - 1)

    nt = int(T_end / dt)

    g0 = 0.5
    alpha = 1.0

    u = np.zeros((nt, nx))
    
    # Intentionally use a smaller initial excitation so we don't blow up too quickly
    # but still excite it enough to observe instability.
    x = np.linspace(0, L, nx)
    u[0, :] = 0.1 * np.sin(np.pi * x / L)
    u[1, :] = u[0, :]

    main_diag = [6.0] * (nx - 2)
    main_diag[0] = 5.0
    main_diag[-1] = 5.0
    diagonals = [
        [1.0] * (nx - 4),
        [-4.0] * (nx - 3),
        main_diag,
        [-4.0] * (nx - 3),
        [1.0] * (nx - 4)
    ]
    D4 = diags(diagonals, offsets=[-2, -1, 0, 1, 2], shape=(nx - 2, nx - 2)).toarray() / (dx**4)

    delay_steps = int(tau / dt)

    memory_term = np.zeros(nx - 2)
    exp_neg_alpha_dt = np.exp(-alpha * dt)
    
    energy_history = []
    
    for n in range(1, nt - 1):
        u_inner = u[n, 1:-1]
        u_xxxx = np.dot(D4, u_inner)
        
        if n > 0:
             memory_term = exp_neg_alpha_dt * memory_term + \
                           (g0 * dt / 2.0) * (exp_neg_alpha_dt * np.dot(D4, u[n-1, 1:-1]) + u_xxxx)

        if n > delay_steps:
            idx_delay = n - delay_steps
            u_t_delayed = (u[idx_delay, 1:-1] - u[max(0, idx_delay - 1), 1:-1]) / dt
        else:
            u_t_delayed = np.zeros(nx - 2)

        u_next_inner = 2 * u_inner - u[n-1, 1:-1] - dt**2 * (u_xxxx - memory_term + mu * u_t_delayed)
        
        u[n+1, 1:-1] = u_next_inner
        u[n+1, 0] = 0.0
        u[n+1, -1] = 0.0

        # Calculate Energy
        u_t_current = (u[n+1, :] - u[n, :]) / dt
        u_xx = np.zeros_like(u[n, :])
        u_xx[1:-1] = (u[n, :-2] - 2*u[n, 1:-1] + u[n, 2:]) / (dx**2)
        
        E_kinetic = 0.5 * np.sum(u_t_current**2) * dx
        E_potential = 0.5 * np.sum(u_xx**2) * dx
        total_E = E_kinetic + E_potential
        
        if np.isnan(total_E) or total_E > 1e10:
            return False # Unstable (blew up)
            
        energy_history.append(total_E)

    # Secondary check: If the final energy is significantly larger than the minimum
    # energy reached, it's oscillating and growing -> unstable
    min_energy = np.min(energy_history)
    final_energy = np.mean(energy_history[-50:]) # Average of last 50 steps
    
    if final_energy > min_energy * 2.0:
        return False # Oscillatory instability/divergence
        
    return True # Stable

def find_critical_tau(mu, tau_min=0.0, tau_max=3.0, tol=0.02):
    """
    Binary search for critical tau given mu.
    """
    print(f"Searching for critical tau at mu = {mu:.2f}...")
    left = tau_min
    right = tau_max
    
    # First, verify tau_max is actually unstable, otherwise increase it
    if simulate_beam_for_threshold(tau_max, mu):
        print(f"  Warning: tau={tau_max} is still stable for mu={mu}. Cannot find upper bound easily.")
        return tau_max
        
    while right - left > tol:
        mid = (left + right) / 2.0
        is_stable = simulate_beam_for_threshold(mid, mu)
        if is_stable:
            left = mid
        else:
            right = mid
            
    crit_tau = (left + right) / 2.0
    print(f"  -> Found critical tau = {crit_tau:.3f}")
    return crit_tau

def inverse_fit(x, a, b):
    return a / x + b

if __name__ == "__main__":
    mu_values = np.linspace(0.1, 1.0, 10)
    tau_crits = []
    
    for mu in mu_values:
        tau_c = find_critical_tau(mu)
        tau_crits.append(tau_c)
        
    tau_crits = np.array(tau_crits)
    
    # Attempt fitting
    try:
        popt, _ = curve_fit(inverse_fit, mu_values, tau_crits, bounds=([0, -np.inf], [np.inf, np.inf]))
        a, b = popt
        fit_y = inverse_fit(mu_values, a, b)
        msg = f"Fit: $\\tau_{{crit}} \\approx {a:.2f} / \\mu + {b:.2f}$"
    except:
        fit_y = None
        msg = "Fit failed"

    # Plot
    plt.figure(figsize=(8, 6))
    plt.plot(mu_values, tau_crits, 'o-', linewidth=2, label="Simulated Threshold")
    
    if fit_y is not None:
        plt.plot(mu_values, fit_y, '--', color='red', label=msg)
    
    plt.fill_between(mu_values, 0, tau_crits, color='blue', alpha=0.1, label='Stable Region')
    plt.fill_between(mu_values, tau_crits, max(tau_crits)*1.2, color='red', alpha=0.1, label='Unstable Region')
    
    plt.xlabel(r'Delay Damping Coefficient ($\mu$)')
    plt.ylabel(r'Critical Time Delay ($\tau_{crit}$)')
    plt.title('Stability Boundary: Threshold Delay vs. Damping Coefficient')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.ylim([0, max(tau_crits) * 1.2])
    plt.tight_layout()
    plt.savefig('threshold_boundary.png', dpi=300)
    print("Saved boundary plot to threshold_boundary.png")
