import numpy as np
import matplotlib.pyplot as plt
from models.classes_CHG4901 import Bioprocess

# Different transfection days
transfection_days = [2, 3, 4, 5]

plt.figure(figsize=(9, 6))

for day in transfection_days:

    model = Bioprocess()

    # Run simulation for 10 days
    model.simulate(
        t_f=10 * 24 * 3600,
        dt=60,
        transfection_day=day
    )

    time_days = model.t / 86400

    # Infectious lentiviral production
    plt.plot(
        time_days,
        model.p_lv_inf,
        label=f"Transfection Day {day}"
    )

plt.xlabel("Time (days)")
plt.ylabel("Infectious Lentiviral Titer (infectious particles/mL)")
plt.title("Effect of Transfection Timing on Lentiviral Production")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("../figures/optimization_transfection.png", dpi=300)
plt.show()
print("\nTRANSFECTION OPTIMIZATION RESULTS")

for day in transfection_days:
    model = Bioprocess()
    model.simulate(
        t_f=10 * 24 * 3600,
        dt=60,
        transfection_day=day
    )

    i = np.argmax(model.p_lv_inf)

    max_titer = model.p_lv_inf[i]
    peak_day = model.t[i] / 86400
    viability = 100 * model.x_v[i] / model.x_t[i]

    print(
        f"Transfection Day {day}: "
        f"Max Titer = {max_titer:.2f}, "
        f"Peak Day = {peak_day:.2f}, "
        f"Viability = {viability:.2f}%"
    )