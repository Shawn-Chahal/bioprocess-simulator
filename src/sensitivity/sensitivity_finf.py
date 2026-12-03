
import numpy as np
import matplotlib.pyplot as plt
from models.classes_CHG4901 import Bioprocess

f_inf_values = [0.003, 0.006, 0.009]

plt.figure(figsize=(9, 6))

print("\nSENSITIVITY ANALYSIS: f_inf")

for f_inf in f_inf_values:

    model = Bioprocess()
    model.f_inf = f_inf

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

    viability = 100 * model.x_v[i] / model.x_t[i]

    print(
        f"f_inf = {f_inf:.3f}: "
        f"Max Titer = {titer[i]:.2f}, "
        f"Peak Day = {time_days[i]:.2f}, "
        f"Viability = {viability:.2f}%"
    )

    plt.plot(
        time_days,
        titer,
        label=f"f_inf = {f_inf:.3f}"
    )

plt.xlabel("Time (days)")
plt.ylabel("Infectious Lentiviral Titer (infectious particles/mL)")
plt.title("Sensitivity Analysis of Infectious Fraction")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("../figures/sensitivity_finf.png", dpi=300)
plt.show()
