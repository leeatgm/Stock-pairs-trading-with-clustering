import pandas as pd
import matplotlib.pyplot as plt

# Load data
file_path = '../dataset/backtest_stock_prices.xlsx'
data = pd.read_excel(file_path, sheet_name='Sheet1').set_index('Trddt')
data.index = pd.to_datetime(data.index)

# Define stocks and compute ratio, rolling means, std, and z-score
stock1, stock2 = '300248','600981'
ratio = data[stock1] / data[stock2]
ratio_5d = ratio.rolling(5).mean()
ratio_60d = ratio.rolling(60).mean()
ratio_60d_std = ratio.rolling(60).std()
zscore = (ratio_5d - ratio_60d) / ratio_60d_std

# full capital per leg ($1), transaction cost, stop loss threshold
tc = 0.00030
stop_loss_threshold = -0.10  # 10% stop loss

# Portfolio initialization
capital = 1.0  # starting with $1 per pair trade
trade_details = []
position_open = False
current_position = 0  # 1 for long pair, -1 for short pair

# Variables for entry details
entry_date = None
entry_price_stock1 = None
entry_price_stock2 = None
shares_stock1 = None
shares_stock2 = None

# Trade loop
for i in range(1, len(zscore)):
    if pd.isna(zscore.iloc[i]):
        continue

    # Open trade if no position is active
    if not position_open:
        if zscore.iloc[i] < -1:
            current_position = 1
            entry_date = zscore.index[i]
            entry_price_stock1 = data[stock1].iloc[i] * (1 + tc)  # buying cost
            entry_price_stock2 = data[stock2].iloc[i] * (1 - tc)  # selling cost
            shares_stock1 = capital / entry_price_stock1
            shares_stock2 = capital / entry_price_stock2
            position_open = True
        elif zscore.iloc[i] > 1:
            current_position = -1
            entry_date = zscore.index[i]
            entry_price_stock1 = data[stock1].iloc[i] * (1 - tc)  # selling cost
            entry_price_stock2 = data[stock2].iloc[i] * (1 + tc)  # buying cost
            shares_stock1 = capital / entry_price_stock1
            shares_stock2 = capital / entry_price_stock2
            position_open = True

    else:
        # Compute mark-to-market PnL with exit cost adjustments
        if current_position == 1:
            mtm_price_stock1 = data[stock1].iloc[i] * (1 - tc)  # if sold now
            mtm_price_stock2 = data[stock2].iloc[i] * (1 + tc)  # if bought now
            pnl1 = shares_stock1 * (mtm_price_stock1 - entry_price_stock1)
            pnl2 = shares_stock2 * (entry_price_stock2 - mtm_price_stock2)
        elif current_position == -1:
            mtm_price_stock1 = data[stock1].iloc[i] * (1 + tc)  # if bought now
            mtm_price_stock2 = data[stock2].iloc[i] * (1 - tc)  # if sold now
            pnl1 = shares_stock1 * (entry_price_stock1 - mtm_price_stock1)
            pnl2 = shares_stock2 * (mtm_price_stock2 - entry_price_stock2)
        current_return = (pnl1 + pnl2) / capital

        # Exit if z-score mean reverts or stop loss triggered
        if abs(zscore.iloc[i]) < 0.5 or current_return < stop_loss_threshold:
            exit_date = zscore.index[i]
            if current_position == 1:
                exit_price_stock1 = data[stock1].iloc[i] * (1 - tc)  # selling cost
                exit_price_stock2 = data[stock2].iloc[i] * (1 + tc)  # buying cost
                pnl1 = shares_stock1 * (exit_price_stock1 - entry_price_stock1)
                pnl2 = shares_stock2 * (entry_price_stock2 - exit_price_stock2)
                leg_info = {'Stock Longed': stock1, 'Stock Shorted': stock2}
            elif current_position == -1:
                exit_price_stock1 = data[stock1].iloc[i] * (1 + tc)  # buying cost
                exit_price_stock2 = data[stock2].iloc[i] * (1 - tc)  # selling cost
                pnl1 = shares_stock1 * (entry_price_stock1 - exit_price_stock1)
                pnl2 = shares_stock2 * (exit_price_stock2 - entry_price_stock2)
                leg_info = {'Stock Longed': stock2, 'Stock Shorted': stock1}
            trade_return = (pnl1 + pnl2) / capital
            capital *= (1 + trade_return)
            trade_details.append({
                **leg_info,
                'Entry Date': entry_date,
                'Exit Date': exit_date,
                'Return (%)': trade_return * 100,
                'Capital After Trade': capital
            })
            position_open = False
            current_position = 0

# Build equity curve: update on exit dates and carry forward
equity = pd.Series(1.0, index=data.index)
if trade_details:
    for trade in trade_details:
        equity.loc[trade['Exit Date']] = trade['Capital After Trade']
    equity = equity.ffill()

start_date = equity.index[0]
end_date = equity.index[-1]


# Print trade summary
trade_details_df = pd.DataFrame(trade_details)
print("Trade Details Summary:")
print(trade_details_df.to_string(index=False))
roi = (capital - 1) * 100
print(f"\nFinal ROI: {roi:.2f}%")

# Plot capital development
if not trade_details_df.empty:
    plt.figure(figsize=(12, 6))
    plt.plot(trade_details_df['Exit Date'], trade_details_df['Capital After Trade'], marker='o', linestyle='-')
    plt.ylabel('Capital')
    plt.title('Development of Capital Over Time')
    plt.grid(True)

# Plot z-score
plt.figure(figsize=(15, 7))
plt.plot(zscore, label='Z-Score')
plt.axhline(1, color='red', linestyle='--', label='Short Trigger')
plt.axhline(-1, color='green', linestyle='--', label='Long Trigger')
plt.axhline(0, color='black', linestyle='-', label='Mean')
long_entries = [trade['Entry Date'] for trade in trade_details if trade['Stock Longed'] == stock1]
short_entries = [trade['Entry Date'] for trade in trade_details if trade['Stock Longed'] == stock2]
plt.scatter(long_entries, zscore.loc[long_entries], color='blue', marker='^', s=100, label='Long Entry')
plt.scatter(short_entries, zscore.loc[short_entries], color='red', marker='v', s=100, label='Short Entry')
plt.legend()
plt.ylabel("Z-score")
plt.title(f"Trading Signals on {stock1} & {stock2}")

plt.show()
