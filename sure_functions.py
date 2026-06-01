import datetime
import numpy as np
import yfinance as yf
import polars as pl
import matplotlib.pyplot as plt
import statsmodels.api as sm 
import os
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

def create_folder(folder_name):
    cwd = os.getcwd()
    folder_path = os.path.join(cwd, folder_name)
    
    if not os.path.exists(folder_path):
        os.mkdir(folder_path)
    
    return folder_path

def get_currency_pairs(series, start_date=None, end_date=None):
    
    series_df = pl.DataFrame()

    for i, currency in enumerate(series):

        close_prices = yf.download(currency, start=start_date, end=end_date, interval="1d")["Close"]
        close_prices = close_prices.interpolate()
        close_prices = close_prices[close_prices > 0]
        log_returns = np.log(close_prices / close_prices.shift(1)).dropna()
        log_returns = log_returns.iloc[1:]

        if currency in ['EURUSD=X', 'GBPUSD=X']:
            log_returns *= -1

        volatility = log_returns.std()
        print("Couple volatility:", volatility)

        log_returns_df = pl.DataFrame({
                    'Date': log_returns.index,
                    currency: log_returns.values.flatten() * 100
                })

        if series_df.is_empty():
            series_df = log_returns_df
        else:
            series_df = series_df.join(
                    log_returns_df,
                    on='Date',
                    how='full'
                ).with_columns(
                    pl.coalesce(["Date", "Date_right"]).alias("Date")
                ).drop("Date_right")

    series_df = series_df.drop_nulls().sort("Date")

    return series_df


def hist_plot(df, folder_name):
    folder_path = create_folder(folder_name)

    for column in df.columns:
        if column != "Date":
            print(f"Generating histogram for column: {column}")  # Debug print
            plt.hist(x=df[column].to_numpy().flatten(), bins=500)
            plt.title(column)
            plt.xlabel("Date")
            plt.ylabel("Log Returns")
            plt.savefig(os.path.join(folder_path, f'{column}.png'), dpi=300)
            plt.close()


# Check the stationarity
def engle_arch_lb(df, signif=0.05, verbose=False):
    p_values = {}

    for column in df.columns:
        if column != "Date":

            adf_test = adfuller(df[column])
            p_values_adf = adf_test[1]

            arch_test = het_arch(df[column])
            p_values_arch = arch_test[1]

            lb_test = acorr_ljungbox(df[column], lags=[1], return_df=True)
            p_values_lb = lb_test["lb_pvalue"].values[0]

            p_values[column] = {
                "p_values_adf": p_values_adf,
                "significative_adf": p_values_adf < signif,
                "p_values_arch": p_values_arch,
                "significative_arch": p_values_arch < signif,
                "p_values_lb": p_values_lb,
                "significative_lb": p_values_lb < signif
                }

            if verbose:
                print(f"Currency: {column}")
                print(f"ADF Statistic: {adf_test[0]}, p-value: {adf_test[1]}")
                print(f"ARCH Statistic: {arch_test[0]}, p-value: {arch_test[1]}")
                print(f"Ljung-Box Statistic: {lb_test['lb_stat'].values[0]}, p-value: {lb_test['lb_pvalue'].values[0]}")
            
    rows = []
    row_names = ["p_values_adf", "significative_adf", "p_values_arch", "significative_arch", "p_values_lb", "significative_lb"]
    
    for test_name in row_names:
        row_data = {"test": test_name}
        for currency in p_values:
            value = p_values[currency][test_name]
            # Convert boolean to 1.0/0.0 if needed
            if isinstance(value, (bool, np.bool_)):
                value = 1.0 if value else 0.0
            row_data[currency] = value
        rows.append(row_data)

    p_values_df = pl.DataFrame(rows)
    
    return p_values_df

def plot_acf_pacf_ts_qq(df, folder_name):
    folder_path = create_folder(folder_name)

    for column in df.columns:
        if column != "Date":
            print(f"Generating ACF/PACF and Time Series plots for column: {column}")
            fig, ax = plt.subplots(2, 1, figsize=(8, 6))
            plot_acf(df[column], ax=ax[0], title=f"ACF - {column}")
            plot_pacf(df[column], ax=ax[1], title=f"PACF - {column}")
            plt.tight_layout()
            plt.savefig(os.path.join(folder_path, f'{column}_acf_pacf.png'), dpi=300)
            plt.close()

            plt.figure(figsize=(12, 6))
            plt.plot(df[column])
            plt.title(f"Time Series - {column}")
            plt.savefig(os.path.join(folder_path, f'{column}_ts.png'), dpi=300)
            plt.close()

            plt.figure(figsize=(12, 6))
            sm.qqplot(df[column], line='s')
            plt.title(f"QQ Plot - {column}")
            plt.savefig(os.path.join(folder_path, f'{column}_qq.png'), dpi=300)
            plt.close()
