import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def load_data(file_path, sheet_name='Sheet1', index_col='Trddt'):
    data = pd.read_excel(file_path, sheet_name=sheet_name)
    data.set_index(index_col, inplace=True)
    data.index = pd.to_datetime(data.index)
    data.columns = data.columns.astype(str)
    return data


def compute_zscore(data, stock1, stock2, short_window=5, long_window=60):
    ratio = data[stock1] / data[stock2]
    ma_short = ratio.rolling(window=short_window).mean()
    ma_long = ratio.rolling(window=long_window).mean()
    std_long = ratio.rolling(window=long_window).std()
    return (ma_short - ma_long) / std_long


def run_backtest(
        data,
        zscore,
        stock1,
        stock2,
        initial_capital=1,
        transaction_cost=0.0003,
        stop_loss_trigger=-0.05,
        entry_threshold=1.0,
        exit_threshold=0.5
):
    capital = initial_capital
    position_open = False
    current_position = 0  # 1 for long, -1 for short
    entry_price_stock1 = entry_price_stock2 = None
    entry_date = None
    entry_index = None
    trades = []
    signals = pd.DataFrame(index=zscore.index, columns=['Position', 'Signal'])
    signals['Position'] = 0
    signals['Signal'] = 0

    for i in range(1, len(zscore)):
        if not position_open:
            if zscore.iloc[i] < -entry_threshold:
                signals.at[zscore.index[i], 'Position'] = 1
                signals.at[zscore.index[i], 'Signal'] = 1
                position_open = True
                current_position = 1
                entry_date = zscore.index[i]
                entry_index = i
                entry_price_stock1 = data[stock1].iloc[i] * (1 + transaction_cost)
                entry_price_stock2 = data[stock2].iloc[i] * (1 - transaction_cost)
            elif zscore.iloc[i] > entry_threshold:
                signals.at[zscore.index[i], 'Position'] = -1
                signals.at[zscore.index[i], 'Signal'] = -1
                position_open = True
                current_position = -1
                entry_date = zscore.index[i]
                entry_index = i
                entry_price_stock1 = data[stock1].iloc[i] * (1 - transaction_cost)
                entry_price_stock2 = data[stock2].iloc[i] * (1 + transaction_cost)
        elif abs(zscore.iloc[i]) < exit_threshold and position_open:
            signals.at[zscore.index[i], 'Position'] = 0
            signals.at[zscore.index[i], 'Signal'] = 0
            exit_date = zscore.index[i]
            exit_price_stock1 = data[stock1].iloc[i] * (1 - transaction_cost)
            exit_price_stock2 = data[stock2].iloc[i] * (1 + transaction_cost)

            if current_position == 1:
                trade_return = ((exit_price_stock1 - entry_price_stock1) / entry_price_stock1) - \
                               ((exit_price_stock2 - entry_price_stock2) / entry_price_stock2)
            else:
                trade_return = ((entry_price_stock1 - exit_price_stock1) / entry_price_stock1) - \
                               ((entry_price_stock2 - exit_price_stock2) / entry_price_stock2)

            capital *= (1 + trade_return)
            print(f"Pair {stock1} vs {stock2}: Trade closed on {exit_date.date()} with capital = {capital:.4f}")
            trades.append({
                'Stock Longed': stock1 if current_position == 1 else stock2,
                'Stock Shorted': stock2 if current_position == 1 else stock1,
                'Entry Date': entry_date,
                'Exit Date': exit_date,
                'Return (%)': trade_return * 100,
                'Capital after trade': capital
            })
            position_open = False
            current_position = 0
        elif position_open and i > entry_index:
            if current_position == 1:
                trade_return_so_far = ((data[stock1].iloc[i] - entry_price_stock1) / entry_price_stock1) - \
                                      ((data[stock2].iloc[i] - entry_price_stock2) / entry_price_stock2)
            else:
                trade_return_so_far = ((entry_price_stock1 - data[stock1].iloc[i]) / entry_price_stock1) - \
                                      ((entry_price_stock2 - data[stock2].iloc[i]) / entry_price_stock2)
            if trade_return_so_far < stop_loss_trigger:
                signals.at[zscore.index[i], 'Position'] = 0
                signals.at[zscore.index[i], 'Signal'] = 0
                exit_date = zscore.index[i]
                exit_price_stock1 = data[stock1].iloc[i] * (1 - transaction_cost)
                exit_price_stock2 = data[stock2].iloc[i] * (1 + transaction_cost)
                capital *= (1 + trade_return_so_far)
                print(f"Pair {stock1} vs {stock2}: Stop loss on {exit_date.date()} with capital = {capital:.4f}")
                trades.append({
                    'Stock Longed': stock1 if current_position == 1 else stock2,
                    'Stock Shorted': stock2 if current_position == 1 else stock1,
                    'Entry Date': entry_date,
                    'Exit Date': exit_date,
                    'Return (%)': trade_return_so_far * 100,
                    'Capital after trade': capital
                })
                position_open = False
                current_position = 0
        else:
            signals.at[zscore.index[i], 'Position'] = signals['Position'].iloc[i - 1]

    trade_details_df = pd.DataFrame(trades)
    return trade_details_df, capital, signals


def plot_multiple_capital(trade_details_list, start_date, initial_capital=1):
    plt.figure(figsize=(12, 6))
    for trade_details, stock1, stock2, final_capital in trade_details_list:
        if not trade_details.empty:
            dates = [start_date] + list(trade_details['Exit Date'])
            capitals = [initial_capital] + list(trade_details['Capital after trade'])
        else:
            dates = [start_date]
            capitals = [initial_capital]
        label = f"{stock1} vs {stock2}"
        plt.plot(dates, capitals, marker='o', label=label)
    plt.xlabel('Date')
    plt.ylabel('Capital ($)')
    plt.title('Capital Evolution for Multiple Pairs')
    #plt.legend()
    plt.grid(True)


def plot_return_distribution_curve(trade_details_list, initial_capital=1):
    # Collect final capital values from all pairs
    final_capitals = [final_capital for _, _, _, final_capital in trade_details_list]

    # Plot Kernel Density Estimate (KDE) for final capital distribution
    plt.figure(figsize=(10, 6))
    sns.kdeplot(final_capitals, color='blue', linewidth=2)

    # Calculate and display basic statistics
    mean_final_capital = np.mean(final_capitals)
    std_dev_final_capital = np.std(final_capitals)
    n = len(final_capitals)

    # Display the stats on the graph
    plt.text(0.95, 0.95, f'Mean Final Capital: {mean_final_capital:.4f}\nStDev: {std_dev_final_capital:.4f}\nN: {n}',
             horizontalalignment='right', verticalalignment='top', transform=plt.gca().transAxes)

    # Customize plot appearance
    plt.xlabel("Final Capital")
    plt.ylabel("Density")
    plt.title("Final Capital Distribution for Cross Sector Using Stock Prices")
    plt.grid(True)


def main():
    file_path = '../dataset/backtest_stock_prices.xlsx'
    data = load_data(file_path)
    initial_capital = 1         # set initial capital to be $1


    # List of pairs to simulate
    pairs = [('002069', '300673'), ('002069', '600467'), ('600359', '600371'), ('000592', '603718'), ('002567', '600467'), ('000702', '002696'), ('000798', '002299'), ('002157', '600201'), ('002852', '600467'), ('600127', '600467')]
    trade_details_list = []

    for stock1, stock2 in pairs:
        print(f"Running backtest for pair: {stock1} vs {stock2}")
        zscore = compute_zscore(data, stock1, stock2, short_window=5, long_window=60)
        trade_details_df, final_capital, signals = run_backtest(
            data=data,
            zscore=zscore,
            stock1=stock1,
            stock2=stock2,
            initial_capital=initial_capital,
            transaction_cost=0.00030,
            stop_loss_trigger=-0.05,
            entry_threshold=1.0,
            exit_threshold=0.5
        )
        overall_roi = (final_capital - initial_capital) / initial_capital * 100
        print(f"Final Capital for {stock1} vs {stock2}: {final_capital:.4f}, Overall ROI: {overall_roi:.2f}%\n")
        trade_details_list.append((trade_details_df, stock1, stock2, final_capital))

    start_date = data.index[0]
    plot_multiple_capital(trade_details_list, start_date, initial_capital)
    plot_return_distribution_curve(trade_details_list, initial_capital)

    plt.show()

if __name__ == "__main__":
    main()
