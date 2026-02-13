# Quantitative Pairs Trading Strategy

## 📌 Project Overview

This project investigates whether financial accounting data can improve a traditional pairs trading strategy in the Chinese A-share market.

Pairs trading is a market-neutral strategy that profits from the mean reversion of the price spread between two related stocks. This project enhances the standard framework by applying K-Means clustering to improve stock pair selection.

The main goal is to compare three approaches:
1. Price-based clustering
2. Financial ratio clustering
3. No clustering baseline

---

## 🧾 Methodology

1. Collect daily stock prices and financial ratios.
2. Cluster stocks using:
   - Historical price movements
   - Financial ratios
3. Apply Engle-Granger cointegration tests to identify mean-reverting pairs.
4. Execute a z-score based trading strategy with transaction costs and stop-loss rules.
5. Backtest and compare performance.

---

## 📊 Results

Backtesting results show:

- **Price-based clustering**
  - Average return: **4.72%**
  - Outperformed Shanghai Stock Exchange Composite Index by ~**1%**
  - Most stable and consistent performance

- **No clustering baseline**
  - Average return: **3.63%**
  - Moderate but less consistent

- **Financial ratio clustering**
  - Average return: **-0.25%**
  - Underperformed other approaches

### 🎯 Conclusion

Financial ratio clustering did not improve trading performance.

Historical price behavior was more effective than accounting fundamentals for constructing profitable pairs trading strategies in this market.

---

## 📂 Project Structure

```
.
├── dataset/
│   ├── agriculture_prices.xlsx
│   ├── backtest_stock_prices.xlsx
│   ├── computer_prices.xlsx
│   ├── merged_stock_prices.xlsx
│   ├── realestate_prices.xlsx
│   ├── retail_prices.xlsx
│   └── winsorized_financial_ratio 5%.csv
│
├── ClusteringFinancialRatios.py
├── ClusteringStockPrices.py
├── FilterCrossSectorPairs.py
├── PairsSelection.py
├── IndividualPairsTrading.py
├── MultipleStockTrading.py
├── FYP DISSERTATION.pdf
└── README.md
```

---

## 🚀 How to Run

Install required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib openpyxl
```

Run in the following order:

```bash
python ClusteringFinancialRatios.py
python ClusteringStockPrices.py
python FilterCrossSectorPairs.py
python PairsSelection.py
python IndividualPairsTrading.py
```

Or run multi-stock simulation:

```bash
python MultipleStockTrading.py
```

---

## 📎 Report

Full dissertation available here:

👉 [View Project Report](./FYP%20DISSERTATION.pdf)


---

## 👤 Author

Nicholas Lee  
BSc Computer Science with Artificial Intelligence  
University of Nottingham Ningbo China
