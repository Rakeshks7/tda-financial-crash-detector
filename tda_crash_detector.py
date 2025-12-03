import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# TDA Imports (Giotto-TDA)
try:
    from gtda.time_series import SingleTakensEmbedding
    from gtda.homology import VietorisRipsPersistence
    from gtda.diagrams import PersistenceEntropy
    from gtda.plotting import plot_diagram
except ImportError:
    print("Error: giotto-tda not found. Please install via: pip install giotto-tda")
    exit()

# ==========================================
# CONFIGURATION
# ==========================================
TICKER = "SPY"
START_DATE = "2018-01-01"
END_DATE = "2023-01-01"

# TDA Parameters
WINDOW_SIZE = 60       # Lookback period (days) for the point cloud
STRIDE = 5             # Step size (calculate every N days to speed up)
EMBEDDING_DIM = 3      # Dimension of the phase space (3D or 4D is standard)
EMBEDDING_TIME_DELAY = 1
HOMOLOGY_DIMENSIONS = [0, 1] # 0 = Connected Components, 1 = Loops

def fetch_data(ticker, start, end):
    """Fetches Adjusted Close data and calculates Log Returns."""
    print(f"Fetching data for {ticker}...")
    # Explicitly set auto_adjust=True to get adjusted prices in 'Close' column
    # and handle the yfinance FutureWarning. 'Adj Close' will not be present.
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)

    if df.empty:
        raise ValueError(f"No data downloaded for ticker {ticker} for the period {start} to {end}. Please check ticker symbol and dates.")

    # With auto_adjust=True, the 'Close' column contains the adjusted prices.
    # The 'Adj Close' column is typically not present.
    if 'Close' in df.columns:
        data = df['Close']
    else:
        # This case indicates an unexpected structure of the downloaded DataFrame
        # for a valid ticker and date range.
        raise KeyError(f"Expected 'Close' column not found in downloaded data for {ticker}. Available columns: {df.columns.tolist()}")

    # Calculate Log Returns (standard for stationarity in finance)
    log_returns = np.log(data / data.shift(1)).dropna()
    return data, log_returns

def build_tda_pipeline():
    """
    Constructs the Scikit-Learn compatible TDA pipeline.

    1. Embedding: Turns time series into point clouds.
    2. Persistence: Calculates the topology (holes/loops) of the cloud.
    3. Entropy: Compress the topology into a single 'Chaos' score.
    """

    # Step 1: Takens Embedding (Time Series -> Point Cloud)
    # We embed the WINDOW of data into a 3D space
    embedder = SingleTakensEmbedding(
        parameters_type="fixed",
        n_jobs=-1,
        time_delay=EMBEDDING_TIME_DELAY,
        dimension=EMBEDDING_DIM
    )

    # Step 2: Persistent Homology (Point Cloud -> Persistence Diagram)
    # We look for H0 (islands) and H1 (loops)
    persistence = VietorisRipsPersistence(
        homology_dimensions=HOMOLOGY_DIMENSIONS,
        n_jobs=-1
    )

    # Step 3: Feature Extraction (Persistence Diagram -> Entropy Score)
    # High entropy = Complex, chaotic topology (Crash Signal)
    # Low entropy = Ordered structure
    entropy = PersistenceEntropy(
        nan_fill_value=0,
        n_jobs=-1
    )

    return embedder, persistence, entropy

def run_analysis(log_returns):
    """
    Runs the rolling window analysis.
    """
    # Ensure `values` is always a 1D array. 
    # If log_returns is a DataFrame with a single column (shape (N, 1)), .values will be 2D. 
    # .ravel() will flatten it to 1D (shape (N,)).
    values = log_returns.values.ravel()
    dates = log_returns.index

    # 1. Create Sliding Windows manually to keep track of dates easier
    # (gtda has SlidingWindow, but manual is clearer for financial date alignment)
    windows = []
    window_dates = []

    print(f"Generating sliding windows (Size: {WINDOW_SIZE}, Stride: {STRIDE})...")

    for i in range(0, len(values) - WINDOW_SIZE, STRIDE):
        # Extract the window
        window = values[i : i + WINDOW_SIZE]
        windows.append(window)
        # We align the date to the END of the window (the day we make the prediction)
        window_dates.append(dates[i + WINDOW_SIZE])

    X = np.array(windows) # Shape: (n_windows, window_size)
    print(f"Processing {len(X)} windows...")

    # 2. Instantiate Pipeline
    embedder, persistence, entropy_calc = build_tda_pipeline()

    # 3. Execute Pipeline
    print("Step 1: Embedding Time Series into Point Clouds...")
    # Apply the embedder to each window individually, as it expects 1D input for each series
    X_embedded_list = []
    for i in range(X.shape[0]):
        # Each X[i, :] is a 1D array representing a single window
        embedded_window = embedder.fit_transform(X[i, :])
        X_embedded_list.append(embedded_window)
    X_embedded = np.array(X_embedded_list) # This will result in shape (n_windows, window_size, embedding_dim)

    print("Step 2: Calculating Persistent Homology (this may take a moment)...")
    X_diagrams = persistence.fit_transform(X_embedded)

    print("Step 3: Calculating Persistence Entropy...")
    X_entropy = entropy_calc.fit_transform(X_diagrams)

    return window_dates, X_entropy, X_diagrams

def plot_results(price_data, analysis_dates, entropy_scores):
    """
    Plots the Asset Price vs The Topological Crash Indicator (Entropy).
    """
    # Extract H1 Entropy (Loops) - usually the best crash indicator
    # X_entropy returns [H0_entropy, H1_entropy]
    h1_entropy = entropy_scores[:, 1]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # Plot 1: Price
    ax1.plot(price_data.index, price_data.values, color='black', label=f'{TICKER} Price')
    ax1.set_title(f"{TICKER} Price History")
    ax1.set_ylabel("Price ($)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Topological Entropy (The Signal)
    # We create a rolling mean of the entropy to smooth out daily noise
    entropy_series = pd.Series(h1_entropy, index=analysis_dates)
    smooth_entropy = entropy_series.rolling(window=5).mean()

    ax2.plot(smooth_entropy.index, smooth_entropy.values, color='red', label='H1 Persistence Entropy (Loop Complexity)')

    # Add thresholds/regime highlighting
    mean_ent = np.nanmean(smooth_entropy)
    std_ent = np.nanstd(smooth_entropy)
    threshold = mean_ent + 1.5 * std_ent

    ax2.axhline(threshold, color='orange', linestyle='--', label='Regime Shift Threshold (+1.5 Sigma)')

    # Highlight areas where entropy is high
    above_threshold = smooth_entropy > threshold
    ax2.fill_between(smooth_entropy.index, 0, max(smooth_entropy), 
                     where=above_threshold, color='red', alpha=0.1, label='Topological Instability')

    ax2.set_title("Topological 'Crash' Indicator (Persistence Entropy)")
    ax2.set_ylabel("Entropy (Complexity)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

def visualize_single_diagram(diagrams, dates, date_str):
    """
    Helper to visualize the actual Persistence Diagram for a specific date.
    Finds the window closest to the target date.
    """
    target_ts = pd.Timestamp(date_str)
    # Find closest index
    closest_idx = np.argmin([abs(d - target_ts) for d in dates])

    print(f"Visualizing Persistence Diagram for window ending: {dates[closest_idx]}")
    plot_diagram(diagrams[closest_idx]).show()

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    # 1. Get Data
    prices, log_rets = fetch_data(TICKER, START_DATE, END_DATE)

    # 2. Run TDA
    dates, entropies, diagrams = run_analysis(log_rets)

    # 3. Plot Automated Results
    plot_results(prices, dates, entropies)

    print("\nAnalysis Complete.")
    print("Interpretation: Spikes in the Red chart (Entropy) indicate the market structure is becoming complex/chaotic.")
    print("This often precedes or coincides with high volatility events.")

    # Optional: Visualizing the actual topology for a specific crash date (e.g., COVID crash)
    # Uncomment the line below to see the interactive diagram
    # visualize_single_diagram(diagrams, dates, "2020-03-20")