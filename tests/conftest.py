import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from automl_agent import Session

DATA = Path(__file__).parent.parent / "datasets"
os.environ.setdefault("OMP_NUM_THREADS", "2")


def csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode()


@pytest.fixture(scope="session")
def titanic() -> Session:
    session = Session()
    session.load((DATA / "titanic.csv").read_bytes(), "titanic.csv")
    session.set_target("survived")
    session.train("quick")
    return session


@pytest.fixture(scope="session")
def penguins() -> Session:
    session = Session()
    session.load((DATA / "penguins.csv").read_bytes(), "penguins.csv")
    session.train("quick")
    return session


@pytest.fixture(scope="session")
def houses() -> Session:
    """A regression table with every kind of mess: money as text, dates, spelling variants, gaps and a sentinel."""
    rng = np.random.default_rng(1)
    n = 400
    area, rooms = rng.uniform(40, 200, n), rng.integers(1, 7, n)
    city = rng.choice(["Kathmandu", "kathmandu ", "Pokhara", "Lalitpur"], n)
    age = np.where(rng.random(n) < 0.2, -1, rng.integers(0, 80, n))
    price = 900 * area + 9000 * rooms + 40000 * (pd.Series(city).str.contains("athmandu")) + rng.normal(0, 6000, n)
    frame = pd.DataFrame(
        {
            "area": area.round(1),
            "rooms": rooms,
            "city": city,
            "building_age": age,
            "tax": [f"${v:,.0f}" for v in price * 0.001 * rng.uniform(0.5, 1.5, n)],
            "sold": pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d"),
            "note": 7,
            "price": price.round(0),
        }
    )
    frame.loc[::9, "area"] = np.nan
    session = Session()
    session.load(csv(frame), "houses.csv")
    session.set_target("price")
    session.train("quick")
    return session
