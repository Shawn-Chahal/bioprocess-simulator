import numpy as np
import matplotlib.pyplot as plt
from models.classes_CHG4901 import Bioprocess

# Initial glucose concentrations (mM)
glucose_concentrations = [10, 15, 20, 25, 30, 35]

plt.figure(figsize=(9, 6))

for glucose in glucose_concentrations:

    model = Bioprocess()

    model.simulate(
        c_glc_0=glucose,
        x_0=1e6,
        t_f=10 * 24 * 3600,
        dt=60,
        transfection_day=3
    )

    time_days = model.t / 86400

    plt.plot(
        time_days,
        model.p_lv_inf,
        label=f"{glucose} mM"
    )

plt.xlabel("Time (days)")
plt.ylabel("Infectious Lentiviral Titer (infectious particles/mL)")
plt.title("Effect of Initial Glucose Concentration on Lentiviral Production")
plt.legend(title="Initial Glucose")
plt.grid(True)
plt.tight_layout()

plt.savefig("../figures/optimization_glucose.png", dpi=300)
plt.show()
print("\nGLUCOSE OPTIMIZATION RESULTS")

for glucose in glucose_concentrations:
    model = Bioprocess()

    model.simulate(
        c_glc_0=glucose,
        x_0=1e6,
        t_f=10 * 24 * 3600,
        dt=60,
        transfection_day=3
    )

    i = np.argmax(model.p_lv_inf)

    max_titer = model.p_lv_inf[i]
    peak_day = model.t[i] / 86400
    viability = 100 * model.x_v[i] / model.x_t[i]

    print(
        f"Glucose = {glucose} mM: "
        f"Max Titer = {max_titer:.2f}, "
        f"Peak Day = {peak_day:.2f}, "
        f"Viability = {viability:.2f}%"
    )