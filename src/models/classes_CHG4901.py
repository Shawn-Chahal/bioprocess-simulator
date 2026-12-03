from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from matplotlib import pyplot as plt
from scipy.special import lambertw

from pathlib import Path

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class Bioprocess:
    k_s_glc: float = 0.41  # mM
    k_s_gln: float = 2.04  # mM
    k_s_lac: float = 1.00  # mM
    k_i_lac: float = 258.0  # mM
    k_i_amm: float = 7.81  # mM

    k_x: float = 0.25 * 10 ** 6  # cells/mL
    x_m: float = 6 * 10 ** 6  # cells/mL
    n: float = 1.330

    k_alpha: float = 1.0

    u_max: float = 2.09 / (24 * 3600)  # s^-1
    u_max_lac: float = 0.8276 / (24 * 3600) * 0.5091 * 10 ** (-6)

    k_d_0: float = 2.00 * 10 ** (-6)  # s^-1

    # Parameter for transfection-related cell death (g3)
    k_it_toxic: float = 1.9e-8  # mL/vp
    k_decomp: float = 0.086 / (24 * 3600)  # s^-1

    # Parameters for total lentiviral particle production (g2)
    u_inf: float = 0.0       # Viral production activation factor
    k_psi: float = 1.8 / 86400  # vp/(cell*s) Viral productivity coefficient
    k_p: float = 0.59 * 0.3 / 86400   # Viral particle loss coefficient (s^-1)

    # Parameters for infectious lentiviral production (g1)
    f_inf: float = 0.006  # Fraction infectieuse
    k_inact: float = 0.48 / 86400  # s^-1


    k_d_max: float = 0.89 / (24 * 3600)  # s^-1
    k_d_gln: float = 0.02
    k_d_lac: float = 0.00209 / (24 * 3600)  # s^-1*mM^-1
    k_d_amm: float = 0.00418 / (24 * 3600)  # s^-1*mM^-1

    k_l: float = 0.003
    k_gi: float = 0.0103

    y_x_glc: float = 0.40 * 10 ** 6  # cells/mmol glc
    y_x_gln: float = 6.00 * 10 ** 6  # cells/mmol gln
    y_x_lac: float = 0.05 * 10 ** 6  # cells/mmol lac

    y_lac_glc: float = 1.49  # mmol_lac/mmol_glc
    y_amm_gln: float = 0.8  # mmol_amm/mmol_gln

    lag_time: float = 12 * 3600  # s, duration of lag phase
    steady_state_frac: float = 0.99

    ph_opt: float = 7.0
    ph_sd: float = 1.0

    k_t: float = 0.7
    temp_min: float = 0
    temp_max: float = 40

    x_v: Optional[np.ndarray] = field(init=False, default=None)
    x_t: Optional[np.ndarray] = field(init=False, default=None)
    c_glc: Optional[np.ndarray] = field(init=False, default=None)
    c_gln: Optional[np.ndarray] = field(init=False, default=None)
    c_lac: Optional[np.ndarray] = field(init=False, default=None)
    c_amm: Optional[np.ndarray] = field(init=False, default=None)
    t: Optional[np.ndarray] = field(init=False, default=None)
    p_lv_tot: Optional[np.ndarray] = field(init=False, default=None)
    p_lv_inf: Optional[np.ndarray] = field(init=False, default=None)

    def simulate(
            self,
            ph=7,
            temp=37,  # C
            c_glc_0=25,  # mM
            c_gln_0=5,  # mM
            c_lac_0=0,  # mM
            c_amm_0=0,  # mM
            x_0=1.0 * 10 ** 6,  # cells/ml
            dt=60,  # s
            t_f=3600 * 24 * 21,  # s
            transfection_day=3  # day
    ):

        t_0 = 0

        c_glc = [c_glc_0]
        c_gln = [c_gln_0]
        c_lac = [c_lac_0]
        c_amm = [c_amm_0]
        x_v = [x_0]
        x_t = [x_0]
        p_lv_tot = [0.0]  # Initial total lentiviral titer
        p_lv_inf = [0.0]  # Initial infectious lentiviral titer
        t = [t_0]
        t_transfection = 3600 * 24 * transfection_day  # s

        while t[-1] < t_f:
            self.u_inf = 1.0 if t[-1] >= t_transfection else 0.0
            # TODO: Model lag phase better
            k_lag = np.log(1 - self.steady_state_frac) / (-self.lag_time)
            alpha = 1 - np.exp(-k_lag * t[-1])

            mu, alpha_sgr = self.specific_growth_rate(ph, temp, c_glc[-1], c_gln[-1], c_lac[-1], c_amm[-1], x_v[-1])
            k_d = self.specific_death_rate(c_lac[-1], c_amm[-1], c_gln[-1])
            k_d = k_d + self.g3(x_v[-1])

            d_x_v = alpha * self.ddt_x_v(mu, k_d, x_v[-1])
            d_x_t = alpha * self.ddt_x_t(mu, x_v[-1])
            d_glc = alpha * self.ddt_glc(mu, x_v[-1], alpha_sgr)
            d_gln = alpha * self.ddt_gln(mu, x_v[-1], c_gln[-1])
            d_lac = alpha * self.ddt_lac(c_lac[-1], c_glc[-1], mu, x_v[-1], alpha_sgr)
            d_amm = alpha * self.ddt_amm(mu, x_v[-1], c_gln[-1])
            d_p_lv_tot = self.ddt_p_lv_tot(x_v[-1], p_lv_tot[-1])
            d_p_lv_inf = self.ddt_p_lv_inf(x_v[-1], p_lv_inf[-1])


            # Euler's method
            x_v_next = max(0, x_v[-1] + d_x_v * dt)
            x_t_next = max(0, x_t[-1] + d_x_t * dt)
            c_glc_next = max(0, c_glc[-1] + d_glc * dt)
            c_gln_next = max(0, c_gln[-1] + d_gln * dt)
            c_lac_next = max(0, c_lac[-1] + d_lac * dt)
            c_amm_next = max(0, c_amm[-1] + d_amm * dt)
            p_lv_tot_next = max(0, p_lv_tot[-1] + d_p_lv_tot * dt)
            p_lv_inf_next = max(0, p_lv_inf[-1] + d_p_lv_inf * dt)

            x_v.append(x_v_next)
            x_t.append(x_t_next)
            c_glc.append(c_glc_next)
            c_gln.append(c_gln_next)
            c_lac.append(c_lac_next)
            c_amm.append(c_amm_next)
            p_lv_tot.append(p_lv_tot_next)
            p_lv_inf.append(p_lv_inf_next)
            t.append(t[-1] + dt)

        self.x_v = np.array(x_v)
        self.x_t = np.array(x_t)
        self.c_glc = np.array(c_glc)
        self.c_gln = np.array(c_gln)
        self.c_lac = np.array(c_lac)
        self.c_amm = np.array(c_amm)
        self.p_lv_tot = np.array(p_lv_tot)
        self.p_lv_inf = np.array(p_lv_inf)
        self.t = np.array(t)

    def visualize(self, filepath, dpi=600):
        line_style = dict(linestyle='-', marker='none')  # marker = 'o',  ms = 0.5, mec = '#000000'

        t_plot = np.array(self.t) / (24 * 3600)
        x_v_plot = np.array(self.x_v) / (10 ** 6)
        x_t_plot = np.array(self.x_t) / (10 ** 6)

        fig_nutrients, ax_nutrients = plt.subplots(
            figsize=(9, 5.5),
            dpi=dpi,
            layout="constrained"
        )

        ax_nutrients.plot(t_plot, self.c_glc, label="Glucose", **line_style)
        ax_nutrients.plot(t_plot, self.c_gln, label="Glutamine", **line_style)
        ax_nutrients.plot(t_plot, self.c_lac, label="Lactate", **line_style)
        ax_nutrients.plot(t_plot, self.c_amm, label="Ammonia", **line_style)

        ax_nutrients.set_xlabel("Time [day]", fontsize=12)
        ax_nutrients.set_ylabel("Concentration [mM]", fontsize=12)
        ax_nutrients.set_title("Nutrients and Metabolites", fontsize=14)
        ax_nutrients.legend(fontsize=11)
        ax_nutrients.grid(True, alpha=0.3)

        fig_nutrients.savefig(FIGURES_DIR / "reference_nutrients.png", dpi=300, bbox_inches="tight")
        plt.close(fig_nutrients)

        fig_cells, ax_cells = plt.subplots(
            figsize=(9, 5.5),
            dpi=dpi,
            layout="constrained"
        )

        ax_cells.plot(t_plot, x_v_plot, label="VCD", **line_style)
        ax_cells.plot(t_plot, x_t_plot, label="TCD", **line_style)

        ax_cells.set_xlabel("Time [day]", fontsize=12)
        ax_cells.set_ylabel(r"Cell Density [$10^6$ cells/mL]", fontsize=12)
        ax_cells.set_title("Cell Density Evolution", fontsize=14)
        ax_cells.legend(fontsize=11)
        ax_cells.grid(True, alpha=0.3)

        fig_cells.savefig(FIGURES_DIR / "reference_cells.png", dpi=300, bbox_inches="tight")
        plt.close(fig_cells)

        fig_viability, ax_viability = plt.subplots(
            figsize=(9, 5.5),
            dpi=dpi,
            layout="constrained"
        )

        viability = 100 * x_v_plot / x_t_plot

        ax_viability.plot(
            t_plot,
            viability,
            label="Cell Viability",
            **line_style
        )

        ax_viability.set_xlabel("Time [day]", fontsize=12)
        ax_viability.set_ylabel("Cell Viability [%]", fontsize=12)
        ax_viability.set_title("Cell Viability Evolution", fontsize=14)
        ax_viability.set_ylim(0, 105)
        ax_viability.legend(fontsize=11)
        ax_viability.grid(True, alpha=0.3)

        fig_viability.savefig(FIGURES_DIR / "reference_viability.png", dpi=300, bbox_inches="tight")
        plt.close(fig_viability)

        # Figure 4: Lentiviral production (g1 and g2)
        fig_lv, ax_lv = plt.subplots(
            figsize=(9, 5.5),
            dpi=dpi,
            layout="constrained"
        )

        # Left Y-axis: Infectious lentivirus (g1)
        ax_lv.plot(
            t_plot,
            self.p_lv_inf,
            color="blue",
            label="Infectious LV (g1)"
        )

        ax_lv.set_xlabel("Time [day]", fontsize=12)
        ax_lv.set_ylabel(
            "Infectious LV Titer [infectious particles/mL]",
            fontsize=12
        )

        # Right Y-axis: Total lentivirus (g2)
        ax_right = ax_lv.twinx()

        ax_right.plot(
            t_plot,
            self.p_lv_tot,
            color="red",
            linestyle="--",
            label="Total LV (g2)"
        )

        ax_right.set_ylabel(
            "Total LV Titer [vp/mL]",
            fontsize=12
        )

        ax_lv.set_title("Lentiviral Production", fontsize=14)
        ax_lv.legend(loc="upper left", fontsize=11)
        ax_right.legend(loc="upper right", fontsize=11)
        ax_lv.grid(True, alpha=0.3)

        fig_lv.savefig("figures/reference_lentivirus.png",
            dpi=300,
            bbox_inches="tight"
        )
        plt.close(fig_lv)


    def f_ph(self, ph):
        return np.exp(-(ph - self.ph_opt) ** 2 / (2 * self.ph_sd ** 2))

    def f_temp(self, temp):
        # TODO: Replace k_t with temp_opt and reparameterize
        z = 2 * np.exp(2 + self.k_t * (self.temp_max - self.temp_min))
        w = np.real(lambertw(z))
        t_opt = self.temp_min + (w - 2) / self.k_t
        f_temp_max = ((t_opt - self.temp_min) ** 2) * (1 - np.exp(self.k_t * (t_opt - self.temp_max)))

        f_temp_ = ((temp - self.temp_min) ** 2) * (1 - np.exp(self.k_t * (temp - self.temp_max)))
        f_temp_ = f_temp_ / f_temp_max
        f_temp_ = np.where(temp > self.temp_min, f_temp_, 0)
        f_temp_ = np.where(temp < self.temp_max, f_temp_, 0)

        return f_temp_

    def f_s_glc(self, c_glc):
        return c_glc / (self.k_s_glc + c_glc)

    def f_s_gln(self, c_gln):
        return c_gln / (self.k_s_gln + c_gln)

    def f_s_lac(self, c_lac):
        return c_lac / (self.k_s_lac + c_lac)

    def f_i_lac(self, c_lac):
        return self.k_i_lac / (self.k_i_lac + c_lac)

    def f_i_amm(self, c_amm):
        return self.k_i_amm / (self.k_i_amm + c_amm)

    def f_x(self, x_v):
        x_v_ = np.clip(x_v, 0, self.x_m)
        return (x_v_ / (self.k_x + x_v_)) * (1 - x_v_ / self.x_m) ** self.n

    def specific_growth_rate(self, ph, temp, c_glc, c_gln, c_lac, c_amm, x_v, mode=2):
        f_ph_ = self.f_ph(ph)
        f_temp_ = self.f_temp(temp)
        f_s_glc_ = self.f_s_glc(c_glc)
        f_s_gln_ = self.f_s_gln(c_gln)
        f_s_lac_ = self.f_s_lac(c_lac)
        f_i_lac_ = self.f_i_lac(c_lac)
        f_i_amm_ = self.f_i_amm(c_amm)
        f_x_ = self.f_x(x_v)

        f_env = f_ph_ * f_temp_ * f_i_lac_ * f_i_amm_ * f_x_
        alpha_sgr = None

        if mode == 1:
            f_s = f_s_glc_ * f_s_gln_
        elif mode == 2:
            alpha_sgr = 1 - np.exp(-self.k_alpha * c_glc)
            f_s_1 = f_s_glc_ * f_s_gln_
            f_s_2 = f_s_lac_ * f_s_gln_
            f_s = alpha_sgr * f_s_1 + (1 - alpha_sgr) * f_s_2
        else:
            f_s = 0

        return self.u_max * f_s * f_env, alpha_sgr

    def specific_death_rate(self, c_lac, c_amm, c_gln, mode=1):
        if mode == 1:
            return self.k_d_0
        elif mode == 2:
            return self.k_d_max * (self.k_d_gln / (self.k_d_gln + c_gln))
        elif mode == 3:
            a = self.k_d_max * (self.k_d_gln / (self.k_d_gln + c_gln))
            return a / ((self.u_max - self.k_d_lac * c_lac) * (self.u_max - self.k_d_amm * c_amm))
        else:
            return None

    def ddt_x_v(self, mu, k_d, x_v):
        return (mu - k_d) * x_v

    def ddt_x_t(self, mu, x_v):
        return mu * x_v

    def ddt_glc(self, mu, x_v, alpha_sgr=None):
        if alpha_sgr is not None:
            q_glc = alpha_sgr * mu / self.y_x_glc
        else:
            q_glc = mu / self.y_x_glc

        return - q_glc * x_v

    def ddt_gln(self, mu, x_v, c_gln):
        q_gln = mu / self.y_x_gln
        return -q_gln * x_v - self.k_decomp * c_gln

    def ddt_lac(self, c_lac, c_glc, mu, x_v, alpha_sgr=None, mode=2):
        if alpha_sgr is not None:
            q_glc = alpha_sgr * mu / self.y_x_glc
            q_lac = (1 - alpha_sgr) * mu / self.y_x_lac
        else:
            q_glc = mu / self.y_x_glc
            q_lac = 0

        if mode == 1:
            return self.y_lac_glc * q_glc * x_v
        elif mode == 2:
            return self.y_lac_glc * q_glc * x_v - q_lac * x_v
        elif mode == 3:
            a = self.y_lac_glc * q_glc * x_v
            return a - self.u_max_lac * (c_lac / (self.k_l + c_lac)) * (self.k_gi / (self.k_gi + c_glc)) * x_v
        else:
            return None

    def ddt_amm(self, mu, x_v, c_gln):
        q_gln = mu / self.y_x_gln
        return self.y_amm_gln * q_gln * x_v + self.k_decomp * c_gln

    def production_total_lentivirus(self, x_v):
        return self.u_inf * self.k_psi * x_v

    def ddt_p_lv_tot(self, x_v, p_lv_tot):
        # g2: total lentiviral particle production
        production = self.production_total_lentivirus(x_v)
        loss = self.k_p * p_lv_tot
        return production - loss


    def ddt_p_lv_inf(self, x_v, p_lv_inf):
        # g1: infectious lentiviral production
        production = self.f_inf * self.production_total_lentivirus(x_v)
        loss = self.k_p * p_lv_inf
        inactivation = self.k_inact * p_lv_inf
        return production - loss - inactivation


    def g3(self, x_v):
        # Additional cell death rate due to transfection
        return self.k_it_toxic * self.production_total_lentivirus(x_v)
