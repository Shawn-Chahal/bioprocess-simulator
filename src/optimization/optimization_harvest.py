import numpy as np
import matplotlib.pyplot as plt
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
time_days = model.t / 86400
infectious_titer = model.p_lv_inf
viability = 100 * model.x_v / model.x_t

# Find optimal harvest time
i = np.argmax(infectious_titer)

optimal_day = time_days[i]
max_titer = infectious_titer[i]
viability_at_peak = viability[i]

# Plot
fig, ax1 = plt.subplots(figsize=(9, 6))

ax1.plot(
    time_days,
    infectious_titer,
    color="blue",
    label="Infectious LV Titer"
)

ax1.set_xlabel("Time (days)")
ax1.set_ylabel("Infectious LV Titer (infectious particles/mL)", color="blue")

harvest_day = 6.5

ax1.axvline(
    harvest_day,
    color="red",
    linestyle="--",
    label=f"Proposed Harvest: Day {harvest_day:.1f}"
)

ax2 = ax1.twinx()

ax2.plot(
    time_days,
    viability,
    color="green",
    label="Cell Viability"
)

ax2.set_ylabel("Cell Viability (%)", color="green")

ax1.set_title("Optimization of Lentiviral Harvest Time")
ax1.grid(True)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2)

plt.tight_layout()
plt.savefig("../figures/optimization_harvest.png", dpi=300)
plt.show()

print("\nHARVEST OPTIMIZATION RESULTS")
print(f"Optimal Harvest Day = {optimal_day:.2f}")
print(f"Maximum Infectious Titer = {max_titer:.2f}")
print(f"Viability at Harvest = {viability_at_peak:.2f}%")
print("\nHARVEST TIME COMPARISON")
print("Day | Infectious Titer | Viability (%)")

harvest_days = [5, 6, 6.5, 7, 7.48, 8, 9, 10]

for day in harvest_days:
    i = np.argmin(np.abs(time_days - day))

    print(
        f"{time_days[i]:.2f} | "
        f"{infectious_titer[i]:.2f} | "
        f"{viability[i]:.2f}"
    )