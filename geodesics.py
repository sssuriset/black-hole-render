"""Schwarzschild photon trajectories, in dimensionless units r_g=GM/c^2."""
import csv
import math
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

G = 6.67430e-11          # m^3 kg^-1 s^-2
C = 299792458.0          # m/s
M_SUN = 1.98847e30       # kg, approximate solar mass
HORIZON = 2.0
PHOTON_SPHERE = 3.0
ISCO = 6.0
BC = 3.0 * math.sqrt(3.0)
U_CAPTURE = 1/(HORIZON*1.0001)  # stop just outside r=2
ROOT = Path(__file__).resolve().parent


def schwarzschild_radius(mass_kg):
    """Event horizon in metres, for a nonrotating uncharged black hole."""
    if not math.isfinite(mass_kg) or mass_kg <= 0:
        raise ValueError("Mass must be positive and finite.")
    return 2*G*mass_kg/C**2


def shadow_angle(r_camera):
    """Angular radius (radians) seen by a static observer outside r=3."""
    if not math.isfinite(r_camera) or r_camera <= PHOTON_SPHERE:
        raise ValueError("This formula uses the exterior observer branch r>3.")
    return math.asin(BC*math.sqrt(1-2/r_camera)/r_camera)


def impact_parameter(r_camera, alpha):
    """b/r_g from the local angle alpha (radians) away from inward radial."""
    if r_camera <= 2 or not 0 <= alpha <= math.pi/2:
        raise ValueError("Require a static camera and an inward or tangential ray.")
    return r_camera*math.sin(alpha)/math.sqrt(1-2/r_camera)


def first_integral(u, p):
    """(du/dphi)^2 + u^2 - 2u^3 = 1/b^2 along a null geodesic."""
    return p*p + u*u - 2*u**3


def deriv(u, p):
    return p, 3*u*u-u


def rk4(u, p, h):
    """One classical RK4 step for the two first-order equations."""
    k1u, k1p = deriv(u, p)
    k2u, k2p = deriv(u + h*k1u/2, p + h*k1p/2)
    k3u, k3p = deriv(u + h*k2u/2, p + h*k2p/2)
    k4u, k4p = deriv(u + h*k3u, p + h*k3p)
    return (u + h*(k1u+2*k2u+2*k3u+k4u)/6,
            p + h*(k1p+2*k2p+2*k3p+k4p)/6)


def shader_step(u, p):
    """The renderer's state-dependent angular spacing (not error control)."""
    return max(min(.05/(1+30*u*u), .3*abs(u)/(abs(p)+1e-30)), 1e-6)


def trace_ray(b, r_camera=30., r_escape=400., step=None, max_steps=5000):
    """Follow a nonradial inward ray from a static camera at r>3.

    b and radii are in gravitational-radius units. End when the path reaches
    the horizon cutoff or an outgoing ray reaches the finite escape sphere.
    A depleted step budget is explicitly unresolved, not captured.
    """
    if not (math.isfinite(b) and b>0 and math.isfinite(r_camera) and
            math.isfinite(r_escape) and 3<r_camera<r_escape):
        raise ValueError("Require b>0 and 3<r_camera<r_escape.")
    if b >= r_camera/math.sqrt(1-2/r_camera):
        raise ValueError("Ray must start inward, not tangential or forbidden.")
    if (step is not None and (not math.isfinite(step) or step<=0)) or max_steps<1:
        raise ValueError("Positive step and step budget required.")
    u = 1/r_camera
    p = math.sqrt(1/b**2-u*u+2*u**3)  # positive derivative means inward
    phi = 0.
    path = [(phi,u,p)]
    outcome = "unresolved"
    for _ in range(max_steps):
        h = shader_step(u,p) if step is None else step
        u_new,p_new = rk4(u,p,h)
        # Refine the final angular step against the terminal radius. This
        # avoids plotting a step overshoot through the horizon or far sphere.
        target = None
        if u_new >= U_CAPTURE:
            outcome, target = "captured", U_CAPTURE
        elif u_new <= 1/r_escape and p_new < 0:
            outcome, target = "escaped", 1/r_escape
        if target is not None:
            left, right = 0., h
            for _ in range(40):
                mid = (left+right)/2
                um, _ = rk4(u,p,mid)
                crossed = um >= target if outcome == "captured" else um <= target
                if crossed:
                    right = mid
                else:
                    left = mid
            h = (left+right)/2
            u_new,p_new = rk4(u,p,h)
        phi += h
        u,p = u_new,p_new
        path.append((phi,u,p))
        if target is not None:
            break
    arr = np.asarray(path)
    drift = np.max(np.abs(first_integral(arr[:,1],arr[:,2])*b**2-1))
    return dict(outcome=outcome, phi=arr[:,0], u=arr[:,1], p=arr[:,2],
                steps=len(arr)-1, invariant_relative_error=float(drift),
                minimum_radius=float(1/np.max(arr[:,1])))


def critical_bracket(tolerance=1e-4, step=.005):
    """Bisect a numerical capture/escape transition; not fit to analytic b_c."""
    lo, hi = 4., 7.
    if trace_ray(lo,step=step)["outcome"]!="captured" or trace_ray(hi,step=step)["outcome"]!="escaped":
        raise RuntimeError("Initial bracket does not straddle the transition.")
    while hi-lo > tolerance:
        mid = (lo+hi)/2
        result = trace_ray(mid,step=step,max_steps=20000)
        if result["outcome"]=="captured":
            lo = mid
        elif result["outcome"]=="escaped":
            hi = mid
        else:
            raise RuntimeError("Unresolved ray during bisection.")
    return lo, hi


def deflection_from_infinity(b, step=.005):
    """Scattering angle for an escaping ray from infinity.

    Start at u=0, p=1/b and interpolate the return through u=0. Subtract pi
    from the swept angle (the straight-line result).
    """
    if b <= BC:
        raise ValueError("This scattering experiment requires b>b_critical.")
    u,p,phi=0.,1/b,0.
    for _ in range(50000):
        un,pn=rk4(u,p,step)
        if un <=0 and pn<0:
            fraction=u/(u-un)
            return phi + fraction*step-math.pi
        if not math.isfinite(un) or un>=U_CAPTURE:
            raise RuntimeError("Ray failed to scatter.")
        u,p,phi=un,pn,phi+step
    raise RuntimeError("Scattering step budget exhausted.")


def run_study(output):
    output.mkdir(parents=True,exist_ok=True)
    rays = [4., 5.1, 5.19, 5.2, 5.4, 7., 10.]
    rows=[]
    fig, ax=plt.subplots(figsize=(7,6.4))
    ax.add_patch(Circle((0,0),HORIZON,color="#111827",label="Event horizon (2 r_g)",zorder=5))
    ax.add_patch(Circle((0,0),PHOTON_SPHERE,fill=False,ls="--",lw=1.5,color="#9ca3af",label="Photon sphere (3 r_g)"))
    shades=plt.cm.viridis(np.linspace(.15,.9,len(rays)))
    for b,color in zip(rays,shades):
        ray=trace_ray(b)
        phi,u=ray["phi"],ray["u"]
        within=u>0
        r=1/u[within]
        # Lines use positive reciprocal radius; escape can cross a distant cutoff.
        ax.plot(r*np.cos(phi[within]),r*np.sin(phi[within]),color=color,lw=1.6,
                label=f'b={b:g}: {ray["outcome"]}')
        rows.append(dict(impact_parameter_rg=b,outcome=ray["outcome"],steps=ray["steps"],
                         swept_angle_rad=float(phi[-1]),minimum_sampled_radius_rg=ray["minimum_radius"],
                         max_relative_invariant_error=ray["invariant_relative_error"]))
    ax.scatter([30],[0],color="#111827",s=32,zorder=6,label="Static camera")
    ax.set(xlim=(-26,34),ylim=(-30,30),aspect="equal",xlabel="x / r_g",ylabel="y / r_g",
           title="Photon capture and scattering")
    ax.legend(fontsize=8, loc="upper left",framealpha=.95); ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/"photon_paths.png",dpi=200);plt.close(fig)
    with (output/"ray_results.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

    lo,hi=critical_bracket()
    # Weak-field leading-order comparison, not an exact finite-b reference.
    deflection_rows=[]
    for b in [20.,50.,100.,200.,500.]:
        angle=deflection_from_infinity(b)
        deflection_rows.append(dict(impact_parameter_rg=b,numerical_deflection_rad=angle,
                                    leading_weak_field_rad=4/b,ratio_to_leading=angle/(4/b)))
    with (output/"deflection.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(deflection_rows[0]));w.writeheader();w.writerows(deflection_rows)
    fig,ax=plt.subplots(figsize=(7,4.3))
    b=np.array([r["impact_parameter_rg"] for r in deflection_rows])
    ax.loglog(b,[r["numerical_deflection_rad"] for r in deflection_rows],"o-",label="Numerical geodesic")
    ax.loglog(b,4/b,"--",label="Leading weak-field approximation: 4/b")
    ax.set(xlabel="Impact parameter b / r_g",ylabel="Deflection (radians)",title="Weak-field limit")
    ax.grid(which="both",alpha=.2);ax.legend();fig.tight_layout();fig.savefig(output/"deflection.png",dpi=200);plt.close(fig)

    print(f"Schwarzschild radius of one solar mass: {schwarzschild_radius(M_SUN)/1000:.6f} km")
    print(f"Analytic critical impact parameter: {BC:.9f} r_g")
    print(f"Numerical capture/escape bracket: [{lo:.9f}, {hi:.9f}] r_g")
    print(f"Static observer at r=30 r_g: shadow angular diameter = {2*math.degrees(shadow_angle(30)):.6f} deg")
    for row in rows:
        print(row)
    for row in deflection_rows: print(row)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"results")
    run_study(parser.parse_args().output)
