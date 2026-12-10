"""
ODE system solvers
version 15.10.2026
@author: serpinsky
"""

import numpy as np

def Euler(ode_system, init_conditions, run_conditions, dt, t_0 = 0, max_steps = 100_000):

    t_values = [t_0]
    y_values = [np.array(init_conditions, dtype = float)]

    i = 0
    t = t_values[i]
    y = y_values[i].copy()

    while run_conditions(t, y) > 0 and i < max_steps:
        k = np.array(ode_system(t, y))
        
        i += 1
        t += dt
        y += k * dt

        t_values.append(t)
        y_values.append(y.copy())

    return np.column_stack([t_values, y_values])

def RungeKutta4(ode_system, init_conditions, run_conditions, dt, t_0 = 0, max_steps = 100_000):

    t_values = [t_0]
    y_values = [np.array(init_conditions, dtype = float)]

    i = 0
    t = t_values[i]
    y = y_values[i].copy()

    while run_conditions(t, y) > 0 and i < max_steps:
        k_1 = np.array(ode_system(t, y))
        k_2 = np.array(ode_system(t + dt / 2, y + k_1 * dt / 2))
        k_3 = np.array(ode_system(t + dt / 2, y + k_2 * dt / 2))
        k_4 = np.array(ode_system(t + dt, y + k_3 * dt))

        i += 1
        t += dt
        y += (k_1 + 2 * k_2 + 2 * k_3 + k_4) * dt / 6

        t_values.append(t)
        y_values.append(y.copy())

    return np.column_stack([t_values, y_values])