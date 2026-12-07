"""Small synthetic dataset with the same kinds of columns as the published one."""

import numpy as np
import pandas as pd


def sample_frame(rows: int = 300) -> pd.DataFrame:
    """The same rows every call: SO2 and, weakly, Temperature follow NO2; Humidity and Site are noise."""
    rng = np.random.default_rng(1)
    humidity = rng.uniform(30, 90, rows)
    no2 = rng.normal(25, 5, rows)
    so2 = 0.3 * no2 + rng.normal(5, 2, rows)
    return pd.DataFrame({
        "Temperature": 20 + 0.1 * no2 + rng.normal(8, 4, rows),
        "Humidity": humidity, "NO2": no2, "SO2": so2,
        "Site": rng.choice(["north", "south", "east"], rows),
    })
