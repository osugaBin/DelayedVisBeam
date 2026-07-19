import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags

def simulate_beam_equation(tau=0.1, mu=0.5, T_end=10.0, dt=0.01):
    """
    Simulates the 1D viscoelastic beam equation with delay:
    u_tt + u_xxxx - \int_0^t g(s) u_xxxx(t-s) ds + \mu u_t(t-\tau) = 0
    with simple boundary conditions: u(0)=u(L)=u_xx(0)=u_xx(L)=0 (hinged ends).
    
    Parameters:
    - tau (float): Time delay.
    - mu (float): Damping coefficient for the delayed term.
    - T_end (float): End time for the simulation.
    - dt (float): Time step size.
    """
    # Spatial parameters
    L = 1.0  # Length of the beam
    nx = 20  # Number of spatial grid points
    dx = L / (nx - 1)
    x = np.linspace(0, L, nx)

    # Time parameters
    nt = int(T_end / dt)
    time = np.linspace(0, T_end, nt)

    # Viscoelastic kernel parameters
    g0 = 0.5  # Must be < alpha to ensure \int g(s) ds < 1
    alpha = 1.0
    def g(s):
        return g0 * np.exp(-alpha * s)

    # Initialize solution arrays
    u = np.zeros((nt, nx))
    
    # Initial conditions (e.g., a sine wave)
    u[0, :] = np.sin(np.pi * x / L)
    # Assume initially at rest: u_t(0, x) = 0, so u[1] approx u[0]
    u[1, :] = u[0, :]

    # Finite difference matrix for 4th derivative (dx^4)
    # Fast implementation using sparse matrices
    main_diag = [6.0] * (nx - 2)
    main_diag[0] = 5.0  # Corresponds to u_xx(0) = 0 hinged boundary
    main_diag[-1] = 5.0 # Corresponds to u_xx(L) = 0 hinged boundary
    diagonals = [
        [1.0] * (nx - 4),
        [-4.0] * (nx - 3),
        main_diag,
        [-4.0] * (nx - 3),
        [1.0] * (nx - 4)
    ]
    D4 = diags(diagonals, offsets=[-2, -1, 0, 1, 2], shape=(nx - 2, nx - 2)).toarray() / (dx**4)

    # Delay steps
    delay_steps = int(tau / dt)

    # Memory term accumulator
    # We use a recursive approach to compute the convolution term efficiently
    memory_term = np.zeros(nx - 2)
    # Precompute exponential decay factor over one time step
    exp_neg_alpha_dt = np.exp(-alpha * dt)
    integral_factor = g0 * dt  # Simple rectangular integration

    energy = []

    # Time-stepping loop
    for n in range(1, nt - 1):
        # Current internal nodes
        u_inner = u[n, 1:-1]
        
        # Calculate 4th spatial derivative
        u_xxxx = np.dot(D4, u_inner)
        
        # Update memory convolution (recursive implementation using trapezoidal rule/Crank-Nicolson)
        # M^n = e^{-alpha dt} M^{n-1} + (g0 * dt / 2) * (e^{-alpha dt} \Delta^2 u^{n-1} + \Delta^2 u^n)
        if n > 0:
             memory_term = exp_neg_alpha_dt * memory_term + \
                           (g0 * dt / 2.0) * (exp_neg_alpha_dt * np.dot(D4, u[n-1, 1:-1]) + u_xxxx)

        # Delay term
        if n > delay_steps:
            # u_t(t - tau) ≈ (u(t - tau) - u(t - tau - dt)) / dt
            # At step n, time is n*dt. Delay is tau.
            # So index is n - delay_steps
            idx_delay = n - delay_steps
            u_t_delayed = (u[idx_delay, 1:-1] - u[max(0, idx_delay - 1), 1:-1]) / dt
        else:
            # If t < tau, the history is assumed to be the initial state (stationary)
            u_t_delayed = np.zeros(nx - 2)

        # Central difference for u_tt: (u_{n+1} - 2u_n + u_{n-1}) / dt^2
        # Explicit scheme:
        # u_{n+1} = 2u_n - u_{n-1} - dt^2 * (u_xxxx - memory_term + mu * u_t_delayed)
        
        u_next_inner = 2 * u_inner - u[n-1, 1:-1] - dt**2 * (u_xxxx - memory_term + mu * u_t_delayed)
        
        # Update solution
        u[n+1, 1:-1] = u_next_inner
        
        # Apply boundary conditions (Hinged: u=0, u_xx=0)
        u[n+1, 0] = 0.0
        u[n+1, -1] = 0.0
        # u_xx=0 is handled implicitly since D4 doesn't reach the boundary and we keep u[0]=u[-1]=0

        # Calculate Energy (Kinetic + Potential)
        # E = 0.5 ||u_t||^2 + 0.5 ||u_xx||^2
        u_t_current = (u[n+1, :] - u[n, :]) / dt
        # Compute u_xx using simple central diff
        u_xx = np.zeros_like(u[n, :])
        u_xx[1:-1] = (u[n, :-2] - 2*u[n, 1:-1] + u[n, 2:]) / (dx**2)
        
        E_kinetic = 0.5 * np.sum(u_t_current**2) * dx
        E_potential = 0.5 * np.sum(u_xx**2) * dx
        total_E = E_kinetic + E_potential
        
        # Break if the simulation becomes unstable (energy blows up)
        if np.isnan(total_E) or total_E > 1e10:
            print(f"Instability detected at t={time[n+1]:.3f}, breaking loop.")
            energy.append(np.nan)
            break
            
        energy.append(total_E)

    # Pad energy with NaNs if broke early so lengths match
    while len(energy) < len(time) - 2:
        energy.append(np.nan)

    return time[:-2], energy, u

# Configuration
simulations = [
    {"tau": 0.01, "mu": 0.5, "label": r"Small Delay ($\tau=0.01$): Stable", "color": "blue"},
    {"tau": 3.14, "mu": 0.5, "label": r"Large Delay ($\tau=3.14$): Unstable", "color": "red"}
]

plt.figure(figsize=(10, 6))

for sim in simulations:
    print(f"Simulating tau = {sim['tau']}, mu = {sim['mu']}...")
    # Use dt=0.001 to satisfy the CFL condition for explicit scheme: dt <= dx^2/2
    time_sim, energy, u = simulate_beam_equation(tau=sim['tau'], mu=sim['mu'], T_end=15.0, dt=0.001)
    
    # Filter out NaNs for plotting if simulation broke early
    time_plot = [t for t, e in zip(time_sim, energy) if not np.isnan(e)]
    energy_plot = [e for e in energy if not np.isnan(e)]
    
    plt.plot(time_plot, energy_plot, label=sim['label'], color=sim['color'])

plt.yscale('log')
plt.xlabel("Time (t)")
plt.ylabel("System Energy (Log Scale)")
plt.title("Energy Evolution of Viscoelastic Beam with Time Delay")
plt.legend()
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.savefig("/Users/bxair/Desktop/AI/LFLiu/NewBeam/delay_comparison_1.png", dpi=300)
print("Simulation complete. Plot saved to delay_comparison.png")
