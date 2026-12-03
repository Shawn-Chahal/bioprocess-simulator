
import numpy as np
import matplotlib.pyplot as plt
from models.classes_CHG4901 import Bioprocess

kinact_values = [0.24, 0.48, 0.72]

plt.figure(figsize=(9, 6))

print("\nSENSITIVITY ANALYSIS: k_inact")

for kinact_day in kinact_values:

    model = Bioprocess()
    model.k_inact = kinact_day / 86400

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
    viable = np.asarray(model.x_v)
    total = np.asarray(model.x_t)

    i = np.argmax(titer)

    viability = 100 * viable[i] / total[i]

    print(
        f"k_inact = {kinact_day:.2f} day^-1: "
        f"Max Titer = {titer[i]:.2f}, "
        f"Peak Day = {time_days[i]:.2f}, "
        f"Viability = {viability:.2f}%"
    )

    plt.plot(
        time_days,
        titer,
        label=f"k_inact = {kinact_day:.2f} day^-1"
    )

plt.xlabel("Time (days)")
plt.ylabel("Infectious Lentiviral Titer (infectious particles/mL)")
plt.title("Sensitivity Analysis of Viral Inactivation")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("../figures/sensitivity_kinact.png", dpi=300)
plt.show()
