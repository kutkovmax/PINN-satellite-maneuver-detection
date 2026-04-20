import numpy as np
from src.config import config

# Constants from Configuration
J2 = config.physics['j2']
R_E = config.physics['r_e']
MU = config.physics['mu']
RHO_0 = 2.2e-4  # kg/km^3 (density at reference altitude)
H_SCALE = 50.0  # km (scale height)
H0 = 500.0  # km (reference altitude for RHO_0)
B_COEFF = 0.02  # m^2/kg (typical for small/medium satellites)
B_COEFF_KM = B_COEFF / 1e6

def compute_density(altitude_km, f107=config.physics['f107_base']):
    """
    Simple exponential atmospheric density model with F10.7 correction.
    
    Args:
        altitude_km (float): Altitude above Earth surface in km.
        f107 (float, optional): Solar flux index F10.7. Defaults to config base value.
        
    Returns:
        float: Atmospheric density in kg/km^3.
    """
    rho = RHO_0 * np.exp(-(altitude_km - H0) / H_SCALE)
    if f107 is not None:
        # Empirical correction for solar activity (simplified)
        rho *= (1 + 0.01 * (f107 - 150))
    return rho

def compute_J2_drag_derivatives(n_rev_day, e, i_deg, a_km, f107=config.physics['f107_base'], b_coeff=B_COEFF):
    """
    Computes time derivative of mean motion (dn/dt).
    Switches between Drag-dominant (Low LEO) and J2-dominant (High LEO) models.
    """
    # Convert units to rad, s, km
    n_rad_s = n_rev_day * (2 * np.pi / 86400.0)
    altitude = a_km - R_E
    i_rad = np.radians(i_deg)
    p = a_km * (1 - e**2)

    # 1. J2 Secular Effect on Mean Anomaly (often used as proxy for n-stability in high LEO)
    # Note: Strictly, J2 doesn't change 'n' secularly, but TLE 'n' often absorbs 
    # J2-induced perturbations. We use a simplified stability term.
    dn_dt_j2 = 0.75 * J2 * n_rad_s * (R_E / p)**2 * (3 * np.cos(i_rad)**2 - 1)
    
    # 2. Drag effect (Dominant below 800km)
    if altitude < 800:
        rho = compute_density(altitude, f107=f107)
        b_coeff_km = b_coeff / 1e6
        dn_dt_drag = (1.5 * b_coeff_km * rho * n_rad_s**2 * a_km) / np.sqrt(1 - e**2)
    else:
        # Above 800km, secular dn/dt is effectively zero for our model's precision
        dn_dt_drag = 0.0
        
    dn_dt_total_rad_s2 = dn_dt_drag
    
    return dn_dt_total_rad_s2 * (86400.0**2 / (2 * np.pi))

if __name__ == "__main__":
    # Test with typical LEO values
    # Iridium 7 altitude ~780km -> a ~ 7158km
    # n ~ 14.3 rev/day
    res = compute_J2_drag_derivatives(14.3, 0.001, 86.4, 7158.0)
    print(f"dn/dt: {res:.2e} rev/day^2")
