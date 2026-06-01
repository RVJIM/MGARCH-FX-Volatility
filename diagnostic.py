from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from scipy.stats import jarque_bera, norm, probplot
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os

class Diagnostic:
    def __init__(self, returns, model, names):
        """
        Parameters:
            returns: np.ndarray, observed returns (with or without date column).
            model: object with 'models' dict that includes 'standardized_residuals' and 'correlation_matrix'.
        """
        # Se returns ha una colonna in più (es. Date), toglila
        self.returns = returns[:, 1:] if returns.shape[1] > model['standardized_residuals'].shape[1] else returns
        self.model = model
        self.n_obs, self.n_assets = self.returns.shape
        self.names = names

        # Usa direttamente gli standardized residuals dal modello
        self.standardized_residuals = model['standardized_residuals']

    def ljung_box_test(self, lags=20):
        pvals = {}
        for i, name in zip(range(self.n_assets), self.names):
            lb_test = acorr_ljungbox(self.standardized_residuals[:, i], lags=lags, return_df=True)
            pvals[f'Asset_{name}'] = lb_test['lb_pvalue'].values
        return pd.DataFrame(pvals)

    def jarque_bera_test(self):
        stats = []
        for i, name in zip(range(self.n_assets), self.names):
            stat, p = jarque_bera(self.standardized_residuals[:, i])
            stats.append({'Asset': name, 'JB Stat': stat, 'p-value': p})
        return pd.DataFrame(stats)

    def arch_test(self, lags=12):
        stats = []
        for i, name in zip(range(self.n_assets), self.names):
            stat = het_arch(self.standardized_residuals[:, i], nlags=lags)
            stats.append({'Asset': name, 'LM Stat': stat[0], 'p-value': stat[1]})
        return pd.DataFrame(stats)

    def plot_residuals(self, save_dir=None, n=None):
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)  # CREA la cartella se non esiste

        for i, name in enumerate(self.names):
            resids = self.standardized_residuals[:, i]
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))

            axes[0, 0].plot(resids)
            axes[0, 0].set_title(f'Standardized Residuals ({name})')

            sns.histplot(resids, kde=True, ax=axes[0, 1])
            axes[0, 1].set_title("Histogram + KDE")

            probplot(resids, dist="norm", plot=axes[1, 0])
            axes[1, 0].set_title("QQ Plot")

            plot_acf(resids, ax=axes[1, 1])
            axes[1, 1].set_title("ACF of Residuals")

            plt.tight_layout()
            filename = f"residuals_{name}_{n}.png"
            path = os.path.join(save_dir, filename)
            plt.savefig(path, bbox_inches='tight')
            print(f"Saved: {path}")
            plt.close()

    def plot_correlation_heatmap(self, time_index=-1, save_dir=None, n=None):
        """Heatmap della matrice di correlazione stimata all'istante `time_index`."""
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)  # CREA la cartella se non esiste

        corr = self.model['correlation_matrix']
        if corr.ndim == 2:
            matrix = corr
        elif corr.ndim == 3 and time_index is not None:
            matrix = corr[time_index]
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(matrix, annot=True, cmap='coolwarm', center=0)
        plt.title("Correlation Matrix Heatmap")
        plt.tight_layout()
        filename = f"heatmap_{n}.png"
        path = os.path.join(save_dir, filename)
        plt.savefig(path, bbox_inches='tight')
        print(f"Saved: {path}")
        plt.close()
