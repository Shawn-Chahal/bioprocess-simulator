
import numpy as np
import matplotlib.pyplot as plt
from models.classes_CHG4901 import Bioprocess

factors = [0.5, 1.0, 1.5]
reference_kpsi = 1.8 / 86400

plt.figure(figsize=(9, 6))

print("\nSENSITIVITY ANALYSIS: k_psi")

for factor in factors:

    model = Bioprocess()
    model.k_psi = reference_kpsi * factor

    model.simulate(
        x_0=1e6,
        c_glc_0=25,
        c_gln_0=5,
        t_f=10 * 86400,
        dt=60,
        transfection_day=3
    )

    time_days = np.asarray(model.t) / 86400
    titer = np.asarray(model.p_lv_inf)

    i = np.argmax(titer)

    viability = (
        100 * model.x_v[i] / model.x_t[i]
    )

    print(
        f"k_psi = {1.8 * factor:.2f} vp/cell/day: "
        f"Max Titer = {titer[i]:.2f}, "
        f"Peak Day = {time_days[i]:.2f}, "
        f"Viability = {viability:.2f}%"
    )

    plt.plot(
        time_days,
        titer,
        label=f"k_psi = {1.8 * factor:.1f} vp/cell/day"
    )

plt.xlabel("Time (days)")
plt.ylabel("Infectious Lentiviral Titer (infectious particles/mL)")
plt.title("Sensitivity Analysis of Viral Productivity")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("../figures/sensitivity_kpsi.png", dpi=300)
plt.show()
