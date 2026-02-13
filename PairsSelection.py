import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, delayed

# List of stock codes to investigate; if empty, check all stocks in the Excel file.
stock_list = []
stock_list_str = [str(item) for item in stock_list]

# Load the Excel file with the stock data (change the file depending on the sector)
file_path = "dataset/realestate_prices.xlsx"
data = pd.read_excel(file_path, sheet_name='Sheet1')
data = data.set_index('Trddt')

# Convert column names to string for consistent matching
data.columns = data.columns.astype(str)

# If a list is provided, filter the data columns accordingly.
if stock_list:
    data = data[stock_list_str]

data = data.resample('W').mean()

# Fill missing values after resampling
data = data.fillna(method='ffill').dropna()


# Detrend the data
def detrend(series, window=252):
    return series - series.rolling(window=window, min_periods=1).mean()


# Half-life calculation
def calculate_half_life(spread):
    spread_lag = spread.shift(1).iloc[1:]
    spread_ret = spread.diff().iloc[1:]
    beta = np.cov(spread_lag, spread_ret)[0, 1] / np.var(spread_lag)
    if beta == 0:
        return np.inf  # avoid division by zero
    half_life = -np.log(2) / beta
    return half_life


# Count mean crossings
def count_mean_crossings(spread):
    mean = spread.mean()
    crossings = ((spread.shift(1) < mean) & (spread > mean)) | \
                ((spread.shift(1) > mean) & (spread < mean))
    return crossings.sum()


# Find cointegrated pairs with Engle-Granger test using multiprocessing
def find_cointegrated_pairs(data, window=52, significance_level=0.0001,
                            min_half_life=5, max_half_life=100, min_mean_crossings=12):
    n = data.shape[1]
    keys = data.keys()
    score_matrix = np.zeros((n, n))
    pvalue_matrix = np.ones((n, n))
    pairs = []

    # Function to process a single pair (i, j)
    def process_pair(i, j):
        S1 = detrend(data[keys[i]], window)
        S2 = detrend(data[keys[j]], window)

        # Run the cointegration test with S1 as the dependent variable
        result_1 = coint(S1, S2)
        score_1 = result_1[0]
        pvalue_1 = result_1[1]

        # Run the cointegration test with S2 as the dependent variable
        result_2 = coint(S2, S1)
        score_2 = result_2[0]
        pvalue_2 = result_2[1]

        # Select the combination with the lowest p-value
        if pvalue_1 < pvalue_2:
            score = score_1
            pvalue = pvalue_1
            spread = S1 - S2
        else:
            score = score_2
            pvalue = pvalue_2
            spread = S2 - S1

        # Calculate half-life of mean reversion
        half_life = calculate_half_life(spread)
        # Calculate mean crossings
        mean_crossings = count_mean_crossings(spread)
        cointegrated = (pvalue < significance_level and
                        min_half_life <= half_life <= max_half_life and
                        mean_crossings >= min_mean_crossings)
        return (i, j, score, pvalue, cointegrated)

    # Generate all pair indices
    pairs_indices = [(i, j) for i in range(n) for j in range(i + 1, n)]

    # Parallel processing using all available cores
    results = Parallel(n_jobs=-1)(delayed(process_pair)(i, j) for i, j in pairs_indices)

    # Fill in the matrices and pairs list based on the results
    for i, j, score, pvalue, cointegrated in results:
        score_matrix[i, j] = score
        pvalue_matrix[i, j] = pvalue
        if cointegrated:
            pairs.append((keys[i], keys[j]))

    return score_matrix, pvalue_matrix, pairs


# Suppress warnings
warnings.filterwarnings("ignore")

# Calculate the Pearson correlation matrix
correlation_matrix = data.corr(method='pearson')

# Plot the heatmap for correlations
fig, ax = plt.subplots(figsize=(10, 10))
sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', linewidths=0.5, vmin=-1, vmax=1)
ax.set_title('Pearson Correlation Heatmap')

# Run the cointegration function with multiprocessing
scores, pvalues, tested_pairs = find_cointegrated_pairs(data)

# Plot the heatmap for cointegration p-values
fig, ax = plt.subplots(figsize=(10, 10))
sns.heatmap(pvalues, xticklabels=data.columns, yticklabels=data.columns, cmap='RdYlGn_r',
            mask=(pvalues >= 0.05), annot=False)
ax.set_title('Engle-Granger Cointegration P-Values Heatmap')
ax.grid(which='both', linestyle='-', linewidth=0.5, color='gray')

print("Cointegrated Pairs:", tested_pairs)

# Create list of all pair combinations with their p-values from the upper triangle of the pvalue_matrix
keys = data.columns
n = len(keys)
all_pairs = []
for i in range(n):
    for j in range(i + 1, n):
        all_pairs.append((keys[i], keys[j], pvalues[i, j]))

# Sort pairs by p-value (ascending order)
all_pairs_sorted = sorted(all_pairs, key=lambda x: x[2])

# Get top 50 and top 10 pairs based on p-values
top_50 = all_pairs_sorted[:50]
top_10 = all_pairs_sorted[:10]

print("\nTop 50 pairs with p-values:")
for pair in top_50:
    print(f"{pair[0]} - {pair[1]} : p-value = {pair[2]:.6f}")

print("\nTop 10 pairs with p-values:")
for pair in top_10:
    print(f"{pair[0]} - {pair[1]} : p-value = {pair[2]:.6f}")

# Format output to display just the pairs as lists of tuples
top_50_pairs = [(x[0], x[1]) for x in top_50]
top_10_pairs = [(x[0], x[1]) for x in top_10]

print("\nTop 50 pairs based on pvalue:", top_50_pairs)
print("\nTop 10 pairs based on pvalue:", top_10_pairs)

plt.show()