
import numpy as np
import matplotlib.pyplot as plt
from models.classes_CHG4901 import Bioprocess

# Viral particle loss coefficients (day^-1)
kp_values = [0.0885, 0.1770, 0.2655]

plt.figure(figsize=(9, 6))

print("\nSENSITIVITY ANALYSIS: k_p")

for kp_day in kp_values:

    model = Bioprocess()

    # Convert day^-1 to s^-1
    model.k_p = kp_day / 86400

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

    max_titer = titer[i]
    peak_day = time_days[i]
    viability = 100 * model.x_v[i] / model.x_t[i]

    print(
        f"k_p = {kp_day:.4f} day^-1: "
        f"Max Titer = {max_titer:.2f}, "
        f"Peak Day = {peak_day:.2f}, "
        f"Viability = {viability:.2f}%"
    )

    plt.plot(
        time_days,
        titer,
        label=f"k_p = {kp_day:.4f} day^-1"
    )

plt.xlabel("Time (days)")
plt.ylabel("Infectious Lentiviral Titer (infectious particles/mL)")
plt.title("Sensitivity Analysis of Viral Particle Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("../figures/sensitivity_kp.png", dpi=300)
plt.show()
