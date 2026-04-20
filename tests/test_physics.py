import unittest
import numpy as np
from src.physics import compute_density, compute_J2_drag_derivatives

class TestPhysics(unittest.TestCase):
    def test_density_f107(self):
        # Test that density increases with solar activity
        alt = 500
        rho_low = compute_density(alt, f107=100)
        rho_high = compute_density(alt, f107=200)
        self.assertGreater(rho_high, rho_low)
        
    def test_drag_derivatives(self):
        # Test that dn/dt is positive (mean motion increases as orbit decays)
        # n=14.3, e=0.001, i=86.4, a=7158
        dn_dt = compute_J2_drag_derivatives(14.3, 0.001, 86.4, 7158.0, f107=150)
        self.assertGreater(dn_dt, 0)
        
    def test_altitude_scaling(self):
        # Test that density decreases with altitude
        rho_500 = compute_density(500)
        rho_800 = compute_density(800)
        self.assertGreater(rho_500, rho_800)

if __name__ == '__main__':
    unittest.main()
