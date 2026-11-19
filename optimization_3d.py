import numpy as np
import matplotlib.pyplot as plt
from src.classes import Bioprocess

# Parameters to explore
toi_values = np.array([0,12,24, 36, 48, 60, 72])
moi_values = np.array([0.1, 0.5, 1, 2, 5])

# Simulation settings
duration_days = 12
dt = 60  # seconds, to be checked against dt=1

TOI, MOI = np.meshgrid(toi_values, moi_values)

# Store results
P_max = np.full(TOI.shape, np.nan)
T_opt = np.full(TOI.shape, np.nan)

for i in range(TOI.shape[0]):
    for j in range(TOI.shape[1]):

        toi_h = TOI[i, j]
        moi = MOI[i, j]

        model = Bioprocess()

        model.simulate(
            toi=toi_h * 3600,
            moi=moi,
            t_f=duration_days * 24 * 3600,
            dt=dt
        )

        time_h = np.asarray(model.t, dtype=float) / 3600
        virus = np.asarray(model.v_ex, dtype=float)

        # Exploratory apparent average productivity
        productivity = np.full(time_h.shape, np.nan)

        valid = time_h > toi_h
        #productivity[valid] = (
            #virus[valid] / time_h[valid]
        #)
        # Convert time from hours to days
        # Convert time from hours to days
        time_days = time_h / 24

         # Include one day for cleaning
        cleaning_time = 1.0

        productivity[valid] = (
            virus[valid] / (time_days[valid] + cleaning_time)
        )


        if not np.any(np.isfinite(productivity)):
            continue

        idx = np.nanargmax(productivity)

        P_max[i, j] = productivity[idx]
        T_opt[i, j] = time_h[idx]

        print(
            f"TOI={toi_h:.0f} h | MOI={moi:.2f} | "
            f"T_opt={T_opt[i,j]:.1f} h | "
            f"P_max={P_max[i,j]:.3e}"
        )

# Find the best combination
best = np.unravel_index(np.nanargmax(P_max), P_max.shape)

best_toi = TOI[best]
best_moi = MOI[best]
best_p = P_max[best]
best_t = T_opt[best]

# 3D surface
fig = plt.figure(figsize=(11, 8))
ax = fig.add_subplot(111, projection="3d")

surface = ax.plot_surface(
    TOI, MOI, P_max,
    cmap="viridis",
    edgecolor="black",
    linewidth=0.3,
    alpha=0.9
)

ax.scatter(
    best_toi, best_moi, best_p,
    color="red",
    s=100,
    label="Best tested combination"
)

ax.set_xlabel("TOI (h)")
ax.set_ylabel("MOI (IVP/cell)")
ax.set_zlabel("Average productivity (IVP/mL/h)")
ax.set_title("HEK293 Adenovirus - TOI/MOI Optimization")

fig.colorbar(surface, ax=ax, shrink=0.6, pad=0.12)
ax.legend()

plt.tight_layout()
plt.savefig("TOI_MOI_optimization_3D.png", dpi=300)
plt.show()

print("\nBEST TESTED COMBINATION")
print(f"TOI = {best_toi:.0f} h")
print(f"MOI = {best_moi:.2f}")
print(f"Harvest time = {best_t:.2f} h")
print(f"Average productivity = {best_p:.3e} IVP/mL/h")

# 3D plot of optimal harvest time
fig2 = plt.figure(figsize=(11, 8))
ax2 = fig2.add_subplot(111, projection="3d")

surface2 = ax2.plot_surface(
    TOI,
    MOI,
    T_opt / 24,  # Convert hours to days
    cmap="plasma",
    edgecolor="black",
    linewidth=0.3,
    alpha=0.9
)

ax2.scatter(
    best_toi,
    best_moi,
    best_t / 24,
    color="red",
    s=100,
    label="Best productivity combination"
)

ax2.set_xlabel("TOI (h)")
ax2.set_ylabel("MOI (IVP/cell)")
ax2.set_zlabel("productivity IVP/ml/day")
ax2.set_title("Optimal Harvest Time vs TOI and MOI")

fig2.colorbar(surface2, ax=ax2, shrink=0.6)
ax2.legend()

plt.tight_layout()
plt.savefig("Optimal_Harvest_Time_3D.png", dpi=300)
plt.show()

print(f"Optimal culture time: {best_t / 24:.2f} days")
print(f"Total cycle time: {best_t / 24 + 1:.2f} days")
print(f"Maximum productivity: {best_p:.3e} IVP/mL/day")

# 2D graph: Productivity vs Harvest Time

model = Bioprocess()

model.simulate(
    toi=best_toi * 3600,
    moi=best_moi,
    t_f=12 * 24 * 3600,
    dt=60
)

time_days = np.asarray(model.t) / (24 * 3600)
virus = np.asarray(model.v_ex)

# One day cleaning
productivity = virus / (time_days + 1)

# Only consider harvest after infection
valid = time_days > best_toi / 24

valid_indices = np.where(valid)[0]
optimal_idx = valid_indices[
    np.argmax(productivity[valid])
]

optimal_time = time_days[optimal_idx]
max_productivity = productivity[optimal_idx]

plt.figure(figsize=(10, 6))

plt.plot(
    time_days[valid],
    productivity[valid],
    label="Productivity"
)

plt.scatter(
    optimal_time,
    max_productivity,
    color="red",
    s=100,
    zorder=5,
    label=f"Maximum: {optimal_time:.2f} days"
)

plt.axvline(
    optimal_time,
    color="red",
    linestyle="--"
)

plt.xlabel("Harvest Time (days)")
plt.ylabel("Productivity (IVP/mL/day)")
plt.title(
    f"Optimal Harvest Time (TOI={best_toi} h, MOI={best_moi})"
)

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print(f"Optimal TOI: {best_toi} h")
print(f"Optimal MOI: {best_moi}")
print(f"Optimal Harvest Time: {optimal_time:.2f} days")
print(f"Total Cycle Time: {optimal_time + 1:.2f} days")
print(f"Maximum Productivity: {max_productivity:.3e} IVP/mL/day")