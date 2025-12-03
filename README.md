Topological Data Analysis (TDA) for Financial Crash Detection

This repository implements a Topological Data Analysis (TDA) pipeline to detect market regime shifts and potential crashes in financial time series data.

Unlike traditional statistical methods (mean, variance) which look at the "size" of the data, TDA looks at the "shape" of the data in high-dimensional phase space. It uses Persistent Homology to measure the complexity of market loops and structures.

Core Concepts

Takens' Embedding: Converts a 1D time series (stock returns) into a 3D point cloud (attractor).

Persistent Homology: Tracks the birth and death of topological features (connected components and loops) as we connect points in the cloud.

Persistence Entropy: A scalar metric summarizing the complexity of the persistence diagram. High entropy often precedes or accompanies market turbulence.

Installation

pip install -r requirements.txt


Usage

Open tda_crash_detector.py.

Edit the CONFIGURATION section to choose your asset:

TICKER = "SPY"        # S&P 500
# TICKER = "^NSEI"    # Nifty 50 (India)
# TICKER = "BTC-USD"  # Bitcoin


Run the script:

python tda_crash_detector.py


Interpretation

The script generates a two-panel plot:

Top: The price history of the asset.

Bottom (Red Line): The H1 Persistence Entropy.

Low Entropy: Market is stable/trending normally.

High Entropy (Spikes): Market structure is becoming chaotic/complex. This often signals a regime shift or higher probability of a crash.

Disclaimer

Educational Purposes Only. This code is a demonstration of mathematical topology applied to financial data. It is not a trading bot and should not be used as the sole basis for investment decisions.

License

MIT License