from pathlib import Path
FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
import os
from models.classes_CHG4901 import Bioprocess

bioprocess = Bioprocess()

bioprocess.simulate(
    ph=7,
    temp=37,
    c_glc_0=25,
    c_gln_0=5,
    x_0=1e6,
    dt=60,
    t_f=10 * 24 * 3600,
    transfection_day=3
)

bioprocess.visualize(filepath=os.path.join("figures", "Figure_Simulation.png"))
