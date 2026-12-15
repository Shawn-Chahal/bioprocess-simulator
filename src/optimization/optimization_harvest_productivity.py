import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from models.classes_CHG4901 import Bioprocess

# Reference simulation
model = Bioprocess()

model.simulate(
    c_glc_0=25,
    c_gln_0=5,
    x_0=1e6,
    transfection_day=3,
    t_f=10 * 24 * 3600,
    dt=60
)

# Simulation results
time_days = np.asarray(model.t) / 86400
infectious_titer = np.asarray(model.p_lv_inf)

viability = (
    100 * np.asarray(model.x_v)
    / np.asarray(model.x_t)
)

# Cleaning time (days)
cleaning_time = 1.0

# Average volumetric productivity
productivity = infectious_titer / (
    time_days + cleaning_time
)

# Optimal harvest based on productivity
i_opt = np.argmax(productivity)

optimal_day = time_days[i_opt]
optimal_titer = infectious_titer[i_opt]
optimal_viability = viability[i_opt]
max_productivity = productivity[i_opt]

# Maximum infectious titer
i_peak = np.argmax(infectious_titer)

peak_day = time_days[i_peak]
peak_titer = infectious_titer[i_peak]
peak_viability = viability[i_peak]
peak_productivity = productivity[i_peak]

# Productivity improvement
gain = 100 * (
    max_productivity / peak_productivity - 1
)

# Percentage of maximum titer retained
titer_retained = 100 * optimal_titer / peak_titer

# Culture time saved (hours)
time_saved = 24 * (peak_day - optimal_day)

# Create figure
fig, ax1 = plt.subplots(figsize=(9, 6))

# Productivity curve
ax1.plot(
    time_days,
    productivity / 1000,
    color="blue",
    linewidth=2,
    label="Average volumetric productivity"
)

ax1.set_xlabel(
    "Time [days]",
    fontsize=12
)

ax1.set_ylabel(
    r"Productivity [$10^3$ model units/day]",
    color="blue",
    fontsize=12
)

ax1.tick_params(axis="y", labelcolor="blue")

# Optimal harvest day
ax1.axvline(
    optimal_day,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Optimal harvest: Day {optimal_day:.2f}"
)

# Maximum productivity point
ax1.scatter(
    optimal_day,
    max_productivity / 1000,
    color="red",
    zorder=5
)

ax1.set_xlim(0, 10)
ax1.set_ylim(bottom=0)
ax1.grid(True, alpha=0.3)

# Second axis: cell viability
ax2 = ax1.twinx()

ax2.plot(
    time_days,
    viability,
    color="green",
    linewidth=2,
    label="Cell viability"
)

ax2.set_ylabel(
    "Cell viability [%]",
    color="green",
    fontsize=12
)

ax2.tick_params(axis="y", labelcolor="green")
ax2.set_ylim(0, 105)

# Figure title
ax1.set_title(
    "Harvest Time Optimization Based on Productivity",
    fontsize=14
)

# Combined legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(
    lines1 + lines2,
    labels1 + labels2,
    loc="upper right",
    fontsize=10
)

plt.tight_layout()

# Save figure in src/figures
figures_dir = Path(__file__).resolve().parent.parent / "figures"
figures_dir.mkdir(parents=True, exist_ok=True)

output_path = figures_dir / "optimization_harvest_productivity.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

# Numerical results
print("\nHARVEST PRODUCTIVITY OPTIMIZATION")
print("-" * 50)

print(f"Optimal harvest day: {optimal_day:.2f}")
print(f"Infectious titer: {optimal_titer:.2f}")
print(f"Cell viability: {optimal_viability:.2f}%")
print(f"Maximum productivity: {max_productivity:.2f}")

print("\nMAXIMUM INFECTIOUS TITER")
print("-" * 50)

print(f"Peak titer day: {peak_day:.2f}")
print(f"Maximum infectious titer: {peak_titer:.2f}")
print(f"Viability at peak: {peak_viability:.2f}%")
print(f"Productivity at peak: {peak_productivity:.2f}")

print("\nPERFORMANCE IMPROVEMENT")
print("-" * 50)

print(f"Productivity gain: {gain:.2f}%")
print(f"Titer retained: {titer_retained:.2f}%")
print(f"Time saved: {time_saved:.2f} hours")

print(f"\nFigure saved to: {output_path}")

plt.show()