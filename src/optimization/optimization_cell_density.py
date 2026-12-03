import numpy as np
import matplotlib.pyplot as plt
from models.classes_CHG4901 import Bioprocess

# Initial cell densities (cells/mL)
initial_densities = [0.5e6, 1e6, 1.5e6, 2e6]

plt.figure(figsize=(9, 6))

for density in initial_densities:

    model = Bioprocess()

    model.simulate(
        x_0=density,
        t_f=10 * 24 * 3600,
        dt=60,
        transfection_day=3
    )

    time_days = model.t / 86400

    plt.plot(
        time_days,
        model.p_lv_inf,
        label=f"{density / 1e6:.1f} million cells/mL"
    )

plt.xlabel("Time (days)")
plt.ylabel("Infectious Lentiviral Titer (infectious particles/mL)")
plt.title("Effect of Initial Cell Density on Lentiviral Production")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("../figures/optimization_cell_density.png", dpi=300)
plt.show()
print("\nINITIAL CELL DENSITY OPTIMIZATION RESULTS")

for density in initial_densities:
    model = Bioprocess()

    model.simulate(
        x_0=density,
        t_f=10 * 24 * 3600,
        dt=60,
        transfection_day=3
    )

    i = np.argmax(model.p_lv_inf)

    max_titer = model.p_lv_inf[i]
    peak_day = model.t[i] / 86400
    viability = 100 * model.x_v[i] / model.x_t[i]

    print(
        f"Initial Density = {density / 1e6:.1f} million cells/mL: "
        f"Max Titer = {max_titer:.2f}, "
        f"Peak Day = {peak_day:.2f}, "
        f"Viability = {viability:.2f}%"
    )
