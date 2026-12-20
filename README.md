# Schwarzschild Black Hole Ray Tracing

I revisited this project after studying the Schwarzschild radius in Astrophysics at Florida Tech. My original interest was visualizing a black hole. The revised project investigates the distinction between its event horizon, photon sphere, and observable shadow. I extended the course material to light propagation in Schwarzschild spacetime and applied numerical integration and convergence analysis from Numerical Analysis and Scientific Computing.

The project contains a real-time WebGL renderer and a separate Python model of photon trajectories. The Python model makes it possible to study the equations and quantify numerical error without relying on the appearance of a rendered image.

![Schwarzschild black hole with an illustrative accretion disk](results/black_hole.png)

## 1. Schwarzschild radius

Let $M$ be the mass of a spherical body, $m$ a test particle's mass, $G$ the gravitational constant, $r$ the radial distance, and $c$ the speed of light. In Newtonian mechanics, the minimum speed needed to escape to infinity follows from setting the total mechanical energy to zero:

$$
\frac{1}{2}mv_{\mathrm{esc}}^2-\frac{GMm}{r}=0.
$$

Solving for the escape speed gives

$$
v_{\mathrm{esc}}=\sqrt{\frac{2GM}{r}}.
$$

Setting this expression equal to $c$ gives the characteristic length

$$
r_s=\frac{2GM}{c^2}.
$$

This is a useful Newtonian motivation for the Schwarzschild radius, not a derivation of an event horizon from Newtonian mechanics. In general relativity, the exterior spacetime of a spherical, nonrotating, uncharged mass is described by the Schwarzschild metric:

$$
ds^2=-\left(1-\frac{2GM}{rc^2}\right)c^2dt^2
+\left(1-\frac{2GM}{rc^2}\right)^{-1}dr^2
+r^2(d\theta^2+\sin^2\theta\,d\phi^2).
$$

The horizon is the surface at which $g^{rr}=1-2GM/(rc^2)=0$. For one solar mass, $r_s\approx 2.9533$ km.

The code uses the gravitational radius $r_g=GM/c^2$ as its length unit and $r_g/c$ as its time unit. Setting $G=c=M=1$ in these units eliminates the explicit mass dependence:

| Physical quantity | Radius or length scale |
|---|---:|
| Event horizon | $2r_g$ |
| Photon sphere | $3r_g$ |
| Innermost stable circular orbit for massive test particles (ISCO) | $6r_g$ |
| Critical impact parameter for photons | $3\sqrt{3}r_g\approx5.196r_g$ |

The critical impact parameter is not a physical orbital radius. It determines the capture boundary for light and is therefore relevant to the apparent shadow.

## 2. Photon trajectories

Light follows null geodesics, along which $ds^2=0$. Spherical symmetry allows any photon trajectory to be described in an orbital plane, so choose $\theta=\pi/2$. All quantities in this section use the dimensionless units introduced above.

Let $\lambda$ denote an affine parameter along a photon trajectory. Stationarity and rotational symmetry give two constants of motion:

$$
E=\left(1-\frac{2}{r}\right)\frac{dt}{d\lambda},
\qquad
L=r^2\frac{d\phi}{d\lambda}.
$$

Substituting these into the null condition gives

$$
\left(\frac{dr}{d\lambda}\right)^2
=E^2-\left(1-\frac{2}{r}\right)\frac{L^2}{r^2}.
$$

Define the impact parameter $b=L/E$, choosing the orientation with $L>0$, and the reciprocal radius $u=1/r$. Since $dr/d\lambda=-L\,du/d\phi$, dividing the radial equation by $L^2$ gives

$$
\left(\frac{du}{d\phi}\right)^2+u^2-2u^3=\frac{1}{b^2}.
$$

Differentiating with respect to $\phi$ gives the orbit equation, which extends continuously through turning points:

$$
\boxed{\frac{d^2u}{d\phi^2}=3u^2-u}.
$$

The term $3u^2$ is absent in the corresponding flat-space light trajectory equation. This is the relativistic correction responsible for light bending in this model.

### Photon sphere and capture threshold

A circular photon orbit requires $du/d\phi=0$ and $d^2u/d\phi^2=0$. The nonzero solution of $3u^2-u=0$ is $u=1/3$, or $r=3r_g$. The orbit is unstable: a small perturbation $u=1/3+\delta$ satisfies $\delta''\approx\delta$, admitting exponentially growing deviations.

Substituting the circular-orbit conditions into the conserved orbit equation,

$$
\frac{1}{b_{\mathrm{crit}}^2}
=\frac{1}{9}-\frac{2}{27}=\frac{1}{27},
$$

gives

$$
b_{\mathrm{crit}}=3\sqrt{3}
$$

in gravitational-radius units. For inward-directed rays from outside the photon sphere, rays below this impact parameter are captured and rays above it scatter outward. The exact critical trajectory approaches the unstable photon orbit asymptotically.

![Numerical photon paths near the capture threshold](results/photon_paths.png)

### Apparent shadow

A static observer at dimensionless radius $r_o>3$ measures a ray angle $\alpha$ relative to the inward radial direction. The local orthonormal frame gives

$$
b=\frac{r_o\sin\alpha}{\sqrt{1-2/r_o}}.
$$

Setting $b=b_{\mathrm{crit}}$, the angular radius of the vacuum shadow is

$$
\alpha_{\mathrm{sh}}=\arcsin\left(
\frac{3\sqrt{3}}{r_o}\sqrt{1-\frac{2}{r_o}}
\right).
$$

At $r_o=30r_g$, the shadow has an angular diameter of approximately $19.2655^\circ$. The horizon radius alone does not predict this apparent size.

## 3. Numerical method

The second-order orbit equation is written as two coupled first-order equations, with $p=du/d\phi$:

$$
\frac{du}{d\phi}=p,\qquad
\frac{dp}{d\phi}=3u^2-u.
$$

Both the Python model and the shader solve this system with the classical fourth-order Runge–Kutta method (RK4). The independent variable is the swept orbital angle, not time. In the Python finite-camera experiments the initial conditions are

$$
u_0=\frac{1}{r_o},\qquad
p_0=\sqrt{\frac{1}{b^2}-u_0^2+2u_0^3}.
$$

The positive root gives inward motion. The integration ends at one of three outcomes:

- Captured: reaches the numerical horizon cutoff $r=2.0002r_g$.
- Escaped: reaches a distant outer sphere (default $400r_g$ in the Python experiment), traveling outward.
- Unresolved: exhausts the integration step budget before either outcome.

The default angular step is state-dependent, decreasing near small radii and distant escape. This is a step-size heuristic, not a local-error-controlled adaptive integrator. The CPU model can also use a fixed angular step and refines the final cutoff crossing. The GPU uses direct threshold checks to keep rendering inexpensive.

The quantity $p^2+u^2-2u^3=1/b^2$ is conserved by the differential equation. Deviations from this value provide a numerical consistency check along each computed trajectory.

## 4. Numerical results

### Capture and escape

The Python solver bisects the capture/escape transition starting from $b=4$ and $b=7$, using a fixed RK4 step of 0.005 radians. The result can be compared with the analytical value derived above.

| Quantity | Result |
|---|---:|
| Analytical critical impact parameter | $5.196152423r_g$ |
| Numerical capture/escape bracket | $5.196136475$–$5.196228027r_g$ |
| Outcome at $b=5.19r_g$ | Captured |
| Outcome at $b=5.20r_g$ | Escaped |
| Maximum relative conservation error across seven representative rays | $1.84\times10^{-8}$ (upper bound) |

The analytical threshold lies inside the numerical bracket. The tests also reproduce fourth-order convergence against a finer-step RK4 reference solution.

[Ray measurements](results/ray_results.csv) · [Full physics output](results/physics_log.txt)

### Weak-field limit

Far from the black hole, the leading-order deflection for a photon from infinity is

$$
\Delta\phi\simeq\frac{4GM}{bc^2}
$$

where $b$ here is a physical length. In gravitational-radius units this becomes $4/b$. The numerical scattering experiment starts at $u=0$, representing infinity, and measures the total swept angle minus $\pi$.

| Impact parameter ($r_g$) | Numerical deflection (rad) | Leading approximation (rad) |
|---:|---:|---:|
| 20 | 0.236136 | 0.200000 |
| 100 | 0.041223 | 0.040000 |
| 500 | 0.008047 | 0.008000 |

Agreement improves as the impact parameter increases, as expected for a weak-field approximation.

![Numerical bending compared with the leading weak-field approximation](results/deflection.png)

### Renderer verification

The renderer traces rays backward from each pixel through the same Schwarzschild orbit equation. Its ray-fate mode ignores the disk and colors captured rays red, escaping rays green, and unresolved rays blue.

![Diagnostic ray-fate image](results/ray_fate.png)

At a camera radius of $30r_g$, a 45-degree vertical field of view, 480 × 300 pixels, and 1024 integration steps:

| Check | Result |
|---|---:|
| Analytical shadow radius in image | 61.46 px |
| Measured center-row shadow radius | 61 px |
| Incorrect capture/escape classifications more than 1.5 px from the predicted boundary | 0 |
| Unresolved pixels | 0 |

Reducing the step budget to 128 produces 17,120 unresolved pixels in the same image. This explains why an insufficient integration budget must not be interpreted as evidence of photon capture. The shaded display uses black as a fallback for unresolved rays; the diagnostic mode distinguishes them from the physical shadow.

The test compiles the actual shader embedded in the HTML file using headless EGL/OpenGL. It does not verify browser controls or frame rate.

[Renderer test results](results/render_checks.json) · [Numerical test log](results/test_log.txt)

## 5. Accretion disk and scope

The displayed disk is an optically thick, geometrically thin annulus with an inner radius of $6r_g$ and a default outer radius of $20r_g$. The inner radius corresponds to the Schwarzschild ISCO. Ray-plane intersections determine where light originates in the disk. The rendering includes a simplified radial emissivity prescription, a gravitational and Doppler frequency shift for circularly orbiting emitters, and a bolometric $g^4$ intensity factor, where $g$ is the measured photon frequency ratio. The color mapping, rotating texture, procedural stars, and tone mapping are illustrative.

The shading toggle switches the frequency-shift and beaming effects without changing null geodesics. The disk rotation control reverses the disk motion, not the black hole's angular momentum. This model does not describe Kerr spacetime, magnetic fields, accretion hydrodynamics, full radiative transfer, or a calibrated astronomical observation. The disk is idealized and exactly coplanar rays require special treatment in a more complete disk model.

## Run locally

Open `index.html` in a WebGL 2-compatible browser. No server or JavaScript dependencies are required.

To reproduce the independent photon trajectory experiments and numerical tests:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python geodesics.py
python -m unittest discover -s tests -v
```

Optional shader verification (requires an EGL-capable OpenGL environment):

```bash
pip install -r requirements-render.txt
python test_render.py
```

| File | Purpose |
|---|---|
| `index.html` | Interactive renderer, including GLSL ray integration |
| `geodesics.py` | CPU trajectory model, capture threshold, conservation and scattering experiments |
| `tests/test_geodesics.py` | Analytical limits, numerical convergence, and classification tests |
| `test_render.py` | Direct shader compilation and shadow measurement |
| `results/` | Reproducible plots, renders, CSVs and test logs |

## Further reading

- Perlick, V., & Tsupko, O. Y. (2022). *Calculating black hole shadows: Review of analytical studies*. Physics Reports, 947, 1–39. [DOI: 10.1016/j.physrep.2021.10.004](https://doi.org/10.1016/j.physrep.2021.10.004) · [arXiv:2105.07101](https://arxiv.org/abs/2105.07101).

The original renderer was revisited with AI assistance for the Python reference model, documentation, and verification.
