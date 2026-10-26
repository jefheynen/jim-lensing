from pathlib import Path
import numpy as np
from jimlensing.interpolation import build_table

Path('tables').mkdir(exist_ok=True)
build_table(np.linspace(0., 1300., 13000), np.linspace(0.1, 3., 1000), 'tables/interpolation.npz')