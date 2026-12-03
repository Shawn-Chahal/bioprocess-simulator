
import numpy as np
import matplotlib.pyplot as plt
from models.classes_CHG4901 import Bioprocess

time_steps = [60, 30, 15]
results = {}
curves = {}

# Run simulations
for dt in time_steps:

    model = Bioprocess()

    model.simulate(
        x_0=1e6,
        c_glc_0=25,
        c_gln_0=5,
        t_f=10 * 24 * 3600,
        dt=dt,
        transfection_day=3
    )

    time_days = np.asarray(model.t) / 86400
    titer = np.asarray(model.p_lv_inf)

    i = np.argmax(titer)

    results[dt] = {
        "titer": titer[i],
        "peak_day": time_days[i]
    }

    curves[dt] = (time_days, titer)

# Print convergence results
print("\nNUMERICAL CONVERGENCE RESULTS")

reference = results[15]["titer"]

for dt in time_steps:
    value = results[dt]["titer"]
    error = abs(value - reference) / reference * 100

    print(
        f"dt = {dt} s: "
        f"Max Titer = {value:.4f}, "
        f"Peak Day = {results[dt]['peak_day']:.4f}, "
        f"Difference vs 15 s = {error:.4f}%"
    )

# Create two-panel figure
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

styles = {
    60: ("blue", "-"),
    30: ("orange", "--"),
    15: ("green", ":")
}

# Left: full simulation curves
for dt in time_steps:
    t, y = curves[dt]
    color, linestyle = styles[dt]

    axes[0].plot(
        t, y,
        color=color,
        linestyle=linestyle,
        linewidth=2,
        label=f"dt = {dt} s"
    )

axes[0].set_xlabel("Time (days)")
axes[0].set_ylabel("Infectious Lentiviral Titer (infectious particles/mL)")
axes[0].set_title("(a) Lentiviral Production")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Right: differences relative to dt = 15 s
t_ref, y_ref = curves[15]

for dt in [60, 30]:
    t, y = curves[dt]

    # Interpolate reference onto the same time points
    y_reference = np.interp(t, t_ref, y_ref)
    difference = np.divide(
        np.abs(y - y_reference) * 100,
        np.abs(y_reference),
        out=np.zeros_like(y_reference),
        where=np.abs(y_reference) > 1e-12
    )

    color, linestyle = styles[dt]

    axes[1].plot(
        t,
        difference,
        color=color,
        linestyle=linestyle,
        linewidth=2,
        label=f"dt = {dt} s vs 15 s"
    )

axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].set_xlabel("Time (days)")
axes[1].set_ylabel("Relative Difference (%)")
axes[1].set_title("(b) Difference Compared to dt = 15 s")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.suptitle("Numerical Convergence of the Euler Method")

plt.tight_layout()
plt.savefig("../figures/convergence_analysis.png", dpi=300)
plt.show()
