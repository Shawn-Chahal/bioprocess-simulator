import numpy as np
import matplotlib.pyplot as plt
from models.classes_CHG4901 import Bioprocess

# Initial glutamine concentrations (mM)
glutamine_concentrations = [1, 2, 3, 4, 5, 6, 8]

plt.figure(figsize=(9, 6))

for glutamine in glutamine_concentrations:

    model = Bioprocess()

    model.simulate(
        c_gln_0=glutamine,
        c_glc_0=25,
        x_0=1e6,
        t_f=10 * 24 * 3600,
        dt=60,
        transfection_day=3
    )

    time_days = model.t / 86400

    plt.plot(
        time_days,
        model.p_lv_inf,
        label=f"{glutamine} mM"
    )

plt.xlabel("Time (days)")
plt.ylabel("Infectious Lentiviral Titer (infectious particles/mL)")
plt.title("Effect of Initial Glutamine Concentration on Lentiviral Production")
plt.legend(title="Initial Glutamine")
plt.grid(True)
plt.tight_layout()

plt.savefig("../figures/optimization_glutamine.png", dpi=300)
plt.show()
print("\nGLUTAMINE OPTIMIZATION RESULTS")

for glutamine in glutamine_concentrations:
    model = Bioprocess()

    model.simulate(
        c_gln_0=glutamine,
        c_glc_0=25,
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
        f"Glutamine = {glutamine} mM: "
        f"Max Titer = {max_titer:.2f}, "
        f"Peak Day = {peak_day:.2f}, "
        f"Viability = {viability:.2f}%"
    )