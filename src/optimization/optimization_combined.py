
import numpy as np
import matplotlib.pyplot as plt
from models.classes_CHG4901 import Bioprocess

# Reference and combined scenarios
scenarios = {
    "Reference": {
        "x_0": 1e6,
        "c_glc_0": 25,
        "c_gln_0": 5,
        "transfection_day": 3
    },
    "Combined": {
        "x_0": 2e6,
        "c_glc_0": 35,
        "c_gln_0": 8,
        "transfection_day": 2
    }
}

plt.figure(figsize=(9, 6))

results = {}

for name, params in scenarios.items():

    model = Bioprocess()

    model.simulate(
        **params,
        t_f=10 * 24 * 3600,
        dt=60
    )

    time_days = np.asarray(model.t) / 86400
    titer = np.asarray(model.p_lv_inf)

    i = np.argmax(titer)

    max_titer = titer[i]
    peak_day = time_days[i]
    viability = 100 * model.x_v[i] / model.x_t[i]

    results[name] = max_titer

    plt.plot(time_days, titer, label=name)

    print(f"\n{name.upper()} SCENARIO")
    print(f"Maximum Titer = {max_titer:.2f}")
    print(f"Peak Day = {peak_day:.2f}")
    print(f"Viability at Peak = {viability:.2f}%")

improvement = (
    (results["Combined"] - results["Reference"])
    / results["Reference"]
) * 100

print(f"\nTiter Improvement = {improvement:.2f}%")

plt.xlabel("Time (days)")
plt.ylabel("Infectious Lentiviral Titer (infectious particles/mL)")
plt.title("Reference vs Combined Operating Conditions")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("../figures/optimization_combined.png", dpi=300)
plt.show()
