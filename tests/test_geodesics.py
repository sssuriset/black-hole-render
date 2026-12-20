import math
import unittest
import numpy as np
from geodesics import (BC, M_SUN, schwarzschild_radius, shadow_angle,
                       impact_parameter, first_integral, rk4, trace_ray,
                       critical_bracket, deflection_from_infinity)


class TestSchwarzschild(unittest.TestCase):
    def test_mass_scaling(self):
        r=schwarzschild_radius(M_SUN)
        self.assertAlmostEqual(r/1000,2.953339,places=6)
        self.assertAlmostEqual(schwarzschild_radius(10*M_SUN)/r,10)

    def test_photon_sphere_equilibrium(self):
        u,p=1/3,0.
        for _ in range(100):
            u,p=rk4(u,p,.01)
        self.assertAlmostEqual(u,1/3,places=14)
        self.assertAlmostEqual(p,0.,places=14)
        self.assertAlmostEqual(first_integral(u,p),1/BC**2,places=14)

    def test_static_observer_shadow(self):
        alpha=shadow_angle(30)
        self.assertAlmostEqual(impact_parameter(30,alpha),BC,places=12)
        self.assertAlmostEqual(2*math.degrees(alpha),19.265465,places=6)

    def test_capture_and_escape(self):
        for b in (4.,5.1,5.19):
            ray=trace_ray(b)
            self.assertEqual(ray["outcome"],"captured")
            self.assertAlmostEqual(ray["minimum_radius"],2.0002,places=8)
            self.assertLess(ray["invariant_relative_error"],1e-6)
        for b in (5.2,5.4,7.,10.):
            ray=trace_ray(b)
            self.assertEqual(ray["outcome"],"escaped")
            self.assertGreater(ray["minimum_radius"],3.)
            self.assertAlmostEqual(1/ray["u"][-1],400.,places=5)
            self.assertLess(ray["invariant_relative_error"],1e-6)

    def test_critical_parameter(self):
        lo,hi=critical_bracket()
        self.assertLess(lo,BC)
        self.assertGreater(hi,BC)
        self.assertLessEqual(hi-lo,.0001)

    def test_step_budget_is_unresolved(self):
        self.assertEqual(trace_ray(5.19,max_steps=10)["outcome"],"unresolved")

    def test_weak_field(self):
        ratio_100=deflection_from_infinity(100)/(4/100)
        ratio_500=deflection_from_infinity(500)/(4/500)
        self.assertGreater(ratio_100,ratio_500)
        self.assertAlmostEqual(ratio_500,1.,delta=.007)

    def test_rk4_fourth_order(self):
        b=5.1
        u0=1/30
        p0=math.sqrt(1/b**2-u0*u0+2*u0**3)
        def advance(n):
            u,p=u0,p0
            for _ in range(n):
                u,p=rk4(u,p,1/n)
            return np.array([u,p])
        exact=advance(20000)
        p=math.log2(np.linalg.norm(advance(20)-exact)/np.linalg.norm(advance(40)-exact))
        self.assertAlmostEqual(p,4.,delta=.15)

    def test_invalid_input(self):
        with self.assertRaises(ValueError): schwarzschild_radius(-1)
        with self.assertRaises(ValueError): shadow_angle(2.5)
        with self.assertRaises(ValueError): trace_ray(100,r_camera=30)
        with self.assertRaises(ValueError): deflection_from_infinity(4.)


if __name__=="__main__":
    unittest.main()
