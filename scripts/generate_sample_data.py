"""Create the synthetic demo dataset (weather, yields, prices) and train the yield model.

    python scripts/generate_sample_data.py

The app also does this automatically on first run if data/processed/ is empty.
"""

import _bootstrap  # noqa: F401

from backend import yield_model
from backend.sample_data import generate_all

if __name__ == "__main__":
    generate_all(verbose=True)
    print("\nTraining yield-risk model ...")
    yield_model.train(verbose=True)
    print("\nDone. Start the app with:  python app.py")
