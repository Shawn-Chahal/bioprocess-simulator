
import numpy as np
import matplotlib.pyplot as plt
from models.classes_CHG4901 import Bioprocess

# Toxicity coefficient sensitivity
reference_toxicity = 1.9e-8
factors = [0.5, 1.0, 1.5]

plt.figure(figsize=(9, 6))

print("\nSENSITIVITY ANALYSIS: g3 TOXICITY")

for factor in factors:

    model = Bioprocess()
    model.k_it_toxic = reference_toxicity * factor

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
        f"Toxicity factor = {factor:.1f}: "
        f"Max Titer = {titer[i]:.2f}, "
        f"Peak Day = {time_days[i]:.2f}, "
        f"Viability = {viability:.2f}%"
    )

    plt.plot(
        time_days,
        titer,
        label=f"Toxicity = {factor:.1f}x reference"
    )

plt.xlabel("Time (days)")
plt.ylabel("Infectious Lentiviral Titer (infectious particles/mL)")
plt.title("Sensitivity Analysis of Transfection Toxicity")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("../figures/sensitivity_toxicity.png", dpi=300)
plt.show()
