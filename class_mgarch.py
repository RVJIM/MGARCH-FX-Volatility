import os
import time
import numpy as np
import polars as pl
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from arch import arch_model
from sure_functions import create_folder
from plotly.subplots import make_subplots
from scipy.optimize import minimize
from plotly.subplots import make_subplots
import plotly.express as px
from scipy.stats import norm
from scipy.linalg import pinv, det
from model_confidence_set import ModelConfidenceSet
        
class MGARCH:
    def __init__(self, returns):
        """
        Initializes the financial model with a specified model type.
        """
        self.n_obs, self.n_assets = returns.shape  # Number of observations and assets
        self.n_assets -= 1  # Adjust for date column
        self.returns = returns[:, 1:]  # Exclude date column, keep only returns
        self.models = {}  # Dictionary to store model results
        self.fitted = False  # Flag to check if the model has been fitted
        self.model_type = None  # Placeholder for selected model type
        self.dates = returns[:, 0] if returns.shape[1] > 0 else None  # Extract dates if available
        self.names = returns.columns[1:] if isinstance(returns, pl.DataFrame) else None  # Asset names
        self.spectral_radius_counter = 0  # Counter for spectral radius checks

    def _ensure_positive_definite(self, matrix):
        """
        Ensures that the matrix is positive definite by adjusting eigenvalues if necessary.
        """
        min_eig = np.min(np.real(np.linalg.eigvals(matrix)))  # Compute smallest eigenvalue

        if min_eig <= 0:
            # Add a small value to the diagonal to ensure positive definiteness
            matrix += (1e-6 - min_eig) * np.eye(matrix.shape[0])

        return matrix  # Return adjusted matrix

    def _ensure_semi_positive_definite(self, matrix):
        """
        Ensures that the matrix is semi-positive definite by zeroing negative eigenvalues.
        """
        sym_matrix = (matrix + matrix.T) / 2  # Symmetrize the matrix
        eigvals, eigvecs = np.linalg.eigh(sym_matrix)  # Eigen-decomposition

        eigvals[eigvals < 0] = 0.0  # Replace negative eigenvalues with zero
        semi_pd_matrix = eigvecs @ np.diag(eigvals) @ eigvecs.T  # Reconstruct matrix

        return (semi_pd_matrix + semi_pd_matrix.T) / 2  # Ensure symmetry again


    def vech_model_fit(self, model_type):
        """
        Fits a SVECH or DVECH GARCH model using maximum likelihood.
        Avoids Cholesky; C is constructed from S directly.
        """

        def vech(matrix):
            return matrix[np.tril_indices_from(matrix)]

        def ivech(vector, n):
            mat = np.zeros((n, n))
            tril = np.tril_indices(n)
            mat[tril] = vector
            mat = mat + np.tril(mat, -1).T
            return mat

        def _parse_params(params):
            match model_type:
                case 'SVECH':
                    alpha, beta = params
                    C = (1 - alpha - beta) * S
                    return vech(C), alpha, beta
                case 'DVECH':
                    alpha_vec, beta_vec = params[:n], params[n:]
                    alpha, beta = np.diag(alpha_vec), np.diag(beta_vec)
                    C_diag = (1 - alpha - beta) @ np.diag(S)
                    return C_diag, alpha, beta
                case _:
                    raise ValueError("Invalid model type.")

        def _vech_loglikelihood(params):
            C, alpha, beta = _parse_params(params)
            ht = np.zeros((self.n_obs, d))
            H = np.zeros((self.n_obs, n, n))  # <-- nuovo: salva tutte le H_t
            ll = 0

            match model_type:
                case 'SVECH':
                    ht[0] = vech(S)
                    H[0] = S

                    for t in range(1, self.n_obs):
                        eps_t = np.outer(returns[t - 1], returns[t - 1])
                        eps_vec = vech(eps_t)
                        ht[t] = C + alpha * eps_vec + beta * ht[t - 1]
                        ht[t] = np.clip(ht[t], 1e-8, None)

                        if np.any(ht[t] <= 0):
                            return 1e6

                        H_t = ivech(ht[t], n)
                        H[t] = H_t

                        try:
                            stddev = np.sqrt(np.diag(H_t))
                            if np.any(stddev <= 0):
                                return 1e6
                            
                            # Compute correlation matrix
                            D_inv = np.diag(1.0 / stddev)
                            correlation_matrix = D_inv @ H_t @ D_inv
                            self.models['correlation_matrix'][t] = correlation_matrix

                            sign, logdet = np.linalg.slogdet(H_t)
                            if sign <= 0:
                                return 1e6
                            inv_H = np.linalg.inv(H_t)
                            quad_form = returns[t] @ inv_H @ returns[t]
                            ll += -0.5 * (n * np.log(2 * np.pi) + logdet + quad_form)
                        except np.linalg.LinAlgError:
                            return 1e6

                case 'DVECH':
                    ht_diag = np.zeros((self.n_obs, n))
                    ht_diag[0] = np.diag(S)
                    H[0] = np.diag(ht_diag[0])

                    for t in range(1, self.n_obs):
                        eps_t = returns[t - 1]
                        ht_diag[t] = C + alpha @ (eps_t**2) + beta @ ht_diag[t - 1]

                        if np.any(ht_diag[t] <= 0):
                            return 1e6

                        H_t = np.diag(ht_diag[t])
                        H[t] = H_t

                        try:
                            stddev = np.sqrt(ht_diag[t])
                            if np.any(stddev <= 0):
                                return 1e6
                            D_inv = np.diag(1.0 / stddev)
                            correlation_matrix = D_inv @ H_t @ D_inv
                            self.models['correlation_matrix'][t] = correlation_matrix

                            sign, logdet = np.linalg.slogdet(H_t)
                            if sign <= 0:
                                return 1e6
                            quad_form = np.sum((returns[t] ** 2) / ht_diag[t])
                            ll += -0.5 * (n * np.log(2 * np.pi) + logdet + quad_form)
                        except np.linalg.LinAlgError:
                            return 1e6

            self.models['conditional_variances'] = H 
            return -ll

        if model_type not in ['SVECH', 'DVECH']:
            raise ValueError("Model type must be 'SVECH' or 'DVECH'")

        start_time = time.time()
        returns = self.returns.to_numpy()
        S = np.cov(returns, rowvar=False)
        n = self.n_assets
        d = int(n * (n + 1) / 2)
        self.models['correlation_matrix'] = np.zeros((self.n_obs, n, n))

        match model_type:
            case 'SVECH':
                initial_params = [0.05, 0.85]
                bounds = [(1e-6, 0.1), (1e-6, 0.98)]
                constraints = ({'type': 'ineq', 'fun': lambda p: 0.98 - (p[0] + p[1])})
            case 'DVECH':
                initial_params = np.concatenate([np.full(n, 0.07), np.full(n, 0.8)])
                bounds = [(1e-6, 0.1)] * n + [(1e-6, 0.98)] * n
                constraints = [{"type": "ineq", "fun": lambda x, i=i: 0.98 - (x[i] + x[i + n])} for i in range(n)]

        results = minimize(_vech_loglikelihood, initial_params, bounds=bounds, method='SLSQP', constraints=constraints)
        C, alpha, beta = _parse_params(results.x)

        match model_type:
            case 'SVECH':
                C_est = ivech(C, n)
            case 'DVECH':
                C_est = C

        time_seconds = round(time.time() - start_time, 2)
        self.model_type = model_type
        print(f"{model_type} fitted in {time_seconds}s | LL: {-results.fun:.1f}")

        self.fitted = True

        self.models.update({
            'C': C_est,
            'alpha': alpha,
            'beta': beta,
            'log_likelihood': results.fun,
            'success': results.success,
            'time_seconds': time_seconds,
            'covariance_matrix': C_est
        })

        standardized_residuals = np.zeros_like(returns)
        for t in range(self.n_obs):
            H_t = self.models['conditional_variances'][t]
            try:
                stddev = np.sqrt(np.diag(H_t))
                if np.any(stddev <= 0) or np.any(np.isnan(stddev)):
                    standardized_residuals[t] = np.nan
                else:
                    D_inv = np.diag(1.0 / stddev)
                    standardized_residuals[t] = D_inv @ returns[t]
            except Exception:
                standardized_residuals[t] = np.nan

        self.models['standardized_residuals'] = standardized_residuals

        return self.models



    def bekk_model_fit(self, model_type='BEKK'):
        """
        Fit multivariate GARCH models (BEKK, DBEKK, SBEKK, Hadamard) with:
        - Simplified targeting: C = (I - A - B) * S
        - Robust numerical handling without Cholesky
        - Efficient positive definiteness enforcement
        """

        def _parse_params(params, model_type, n):
            """Parse parameters into matrices with bounds enforcement."""
            match model_type:
                case 'BEKK':
                    alpha = params[:n*n].reshape(n, n, order='F')
                    beta = params[n*n:2*n*n].reshape(n, n, order='F')
                case 'Hadamard':
                    alpha = params[:n*n].reshape(n, n)
                    beta = params[n*n:].reshape(n, n)
                case 'DBEKK':
                    alpha, beta = params[:n], params[n:]
                    alpha, beta = np.diag(alpha), np.diag(beta)
                case 'SBEKK':
                    alpha, beta = params
            return alpha, beta

        def _compute_C_target(S, alpha, beta, model_type):
            """
            Simplified targeting: C = (I - A - B)*S
            with safeguards for positive definiteness
            """
            try:
                match model_type:
                    case 'BEKK':
                        C = S - alpha @ S - beta @ S
                    case 'Hadamard' | 'SBEKK':
                        C = S - alpha * S - beta * S
                
                # Symmetrize and ensure positive definiteness
                C = (C + C.T) / 2
                min_eig = np.min(np.real(np.linalg.eigvals(C)))
                if min_eig <= 1e-8:
                    C += (1e-8 - min_eig) * np.eye(S.shape[0])
                
                if model_type == 'DBEKK':
                    S = np.diag(S)
                    C = S - alpha * S - beta * S
                
                return C
            except:
                return 0.95 * S  # Fallback to scaled sample covariance

        def _compute_H_series(alpha, beta, C):
            """Compute conditional covariances with overflow protection."""
            if model_type == 'DBEKK':
                H = np.zeros((self.n_obs, n))
                ht_diag = np.zeros((self.n_obs, n))
                ht_diag[0] = np.diag(S)
            else:
                H = np.zeros((self.n_obs, self.n_assets, self.n_assets))
                H[0] = S
            
            for t in range(1, self.n_obs):
                try:
                    eps = returns[t-1]
                    eps_outer = np.outer(eps, eps)
                    
                    # Compute H_t with model-specific operations
                    match model_type:
                        case 'BEKK':
                            H[t] = C + alpha @ eps_outer @ alpha.T + beta @ H[t-1] @ beta.T

                            # Numerical safeguards
                            H[t] = np.clip(H[t], -1e8, 1e8)  # Clip extreme values
                            H[t] = (H[t] + H[t].T) / 2      # Ensure symmetry
                            
                            # Simplified positive definiteness check
                            if np.trace(H[t]) <= 0 or np.any(np.diag(H[t]) <= 0):
                                raise ValueError("Non-positive diagonal elements")
                            
                        case 'DBEKK':
                            ht_diag = C + alpha * (eps**2) + beta * np.diag(H[t - 1])
                            H[t] = np.diag(ht_diag)     

                        case 'Hadamard' | 'SBEKK':
                            H[t] = C + alpha * eps_outer + beta * H[t]
                            # Numerical safeguards
                            H[t] = np.clip(H[t], -1e8, 1e8)  # Clip extreme values
                            H[t] = (H[t] + H[t].T) / 2      # Ensure symmetry
                            
                            # Simplified positive definiteness check
                            if np.trace(H[t]) <= 0 or np.any(np.diag(H[t]) <= 0):
                                raise ValueError("Non-positive diagonal elements")
                        
                except:
                    H[t:] = np.maximum(S[None,:,:], 1e-8)  # Fill with safeguarded S
                    break
                    
            return H

        def _bekk_loglikelihood(params):
            """Negative log-likelihood using direct inverse (no Cholesky)."""
            try:
                alpha, beta = _parse_params(params, model_type, self.n_assets)
                C = _compute_C_target(S, alpha, beta, model_type)
                H = _compute_H_series(alpha, beta, C)
                    
                ll = 0
                for t in range(1, self.n_obs):
                    try:
                        # Direct inverse with determinant
                        sign, logdet = np.linalg.slogdet(H[t])
                        if sign <= 0:
                            return 1e6
                        
                        # Compute correlation matrices
                        diag_sqrt = np.sqrt(np.diag(H[t]))
                        D_inv = np.diag(1.0 / np.maximum(diag_sqrt, 1e-8))
                        correlation_matrix = D_inv @ H[t] @ D_inv
                        self.models['correlation_matrix'][t] = correlation_matrix

                        inv_H = np.linalg.inv(H[t])
                        ll += -0.5 * (self.n_assets*np.log(2*np.pi) + logdet + 
                                    returns[t] @ inv_H @ returns[t])
                        
                    except:
                        print('suca')
                        return 1e6
                        
                return -ll
            except:
                return 1e6

        # === Main fitting procedure ===
        start_time = time.time()
        returns = self.returns.to_numpy()
        S = np.cov(returns, rowvar=False)
        n = self.n_assets
        self.models['correlation_matrix'] = np.zeros((self.n_obs, n, n))

        # Initialize parameters with sensible defaults
        match model_type:
            case 'BEKK':
                init_params = np.concatenate([
                    0.05 * np.eye(n).flatten('F'),
                    0.7 * np.eye(n).flatten('F')
                ])
                bounds = [(0.00, 0.1)] * (n*n) + [(0.1, 0.85)] * (n*n)
                
            case 'DBEKK':
                init_params = np.concatenate([
                    np.full(n, 0.05),
                    np.full(n, 0.70)
                ])
                bounds = [(0.01, 0.2)] * n + [(0.5, 0.75)] * n
                constraints = [{
                    'type': 'ineq',
                    'fun': lambda x, i=i: 0.99 - (x[i] + x[n+i])
                } for i in range(n)]
                
            case 'SBEKK':
                init_params = np.array([0.05, 0.85])
                bounds = [(0.01, 0.2), (0.5, 0.95)]
                constraints = [{
                    'type': 'ineq',
                    'fun': lambda x: 0.99 - (x[0] + x[1])
                }]
                
            case 'Hadamard':
                init_params = np.concatenate([
                    0.02 * np.ones(n*n),
                    0.7 * np.ones(n*n)
                ])
                bounds = [(0.01, 0.3)] * (n*n) + [(0.5, 0.9)] * (n*n)

        # Optimize with conservative settings
        results = minimize(
            _bekk_loglikelihood,
            init_params,
            bounds=bounds,
            method='SLSQP',
            constraints=constraints if model_type in ['DBEKK', 'SBEKK'] else None,
            options={'maxiter': 500}
        )

        # Store results
        alpha, beta = _parse_params(results.x, model_type, n)
        C = _compute_C_target(S, alpha, beta, model_type)
        H = _compute_H_series(alpha, beta, C)

        time_seconds = round(time.time()-start_time, ndigits=2)
        self.model_type = model_type
        print(f"{model_type} fitted in {time_seconds}s | LL: {-results.fun:.1f}")
        
        # Store model results
        self.fitted = True
        self.models.update({
            'C': C,
            'alpha': alpha,
            'beta': beta,
            'conditional_variances': H,
            'log_likelihood': -results.fun,
            'success': results.success,
            'time_seconds': time_seconds
        })
        
        # Compute standardized residuals
        standardized_residuals = np.zeros_like(returns)
        for t in range(self.n_obs):
            H_t = self.models['conditional_variances'][t]
            try:
                stddev = np.sqrt(np.diag(H_t))
                if np.any(stddev <= 0) or np.any(np.isnan(stddev)):
                    standardized_residuals[t] = np.nan
                else:
                    D_inv = np.diag(1.0 / stddev)
                    standardized_residuals[t] = D_inv @ returns[t]
            except Exception:
                standardized_residuals[t] = np.nan

        self.models['standardized_residuals'] = standardized_residuals

        return self.models



    def ogarch_model_fit(self, n_factors=None, variance_explained=0.90, foldern_name='OGARCH'):
        """
        Complete OGARCH implementation with error handling.
        """

        # Define log-likelihood function
        def ogarch_loglikelihood(factors, cond_vars):
            """
            Compute the negative log-likelihood 'normal' given OGARCH parameters.
            """
            ll = 0.0
            n_factors = factors.shape[1]
            const = -0.5 * np.log(2 * np.pi)
            for t in range(len(factors)):
                for i in range(n_factors):
                    sigma2 = cond_vars[t, i]
                    f = factors[t, i]
                    ll += const - 0.5 * (np.log(sigma2) + (f ** 2) / sigma2)
            
            return -ll

        # Start timing
        start_time = time.time()

        # === Begin fitting procedure ===
        # 1. Extract residuals (assumed returns without the first column like 'Date')
        residuals = self.returns.select(self.names).to_numpy()

        # 2. Standardize residuals (mean 0, std 1)
        standardized = (residuals - residuals.mean(axis=0)) / residuals.std(axis=0)

        # 3. Principal Component Analysis (PCA) to extract orthogonal factors
        pca = PCA()
        factors = pca.fit_transform(standardized)

        # 4. Determine number of factors based on variance explained or use user-defined
        if n_factors is None:
            explained = np.cumsum(pca.explained_variance_ratio_)
            n_factors = np.where(explained >= variance_explained)[0][0] + 1

        # 5. Fit GARCH(1,1) models to selected PCA factors
        garch_models = []
        for i in range(n_factors):
            model = arch_model(factors[:, i], vol='Garch', p=1, q=1)
            res = model.fit(update_freq=0, disp='off')
            garch_models.append(res)

        # 6. Compute conditional variances and covariances
        V = np.diag(residuals.std(axis=0))  # std dev 
        Delta = np.diag(pca.explained_variance_[:n_factors])  # eigenvalues
        Delta_sqrt = np.sqrt(Delta)
        P_loadings = pca.components_[:n_factors].T  # loadings PCA transpose
        
        # 7. Reconstruct time-varying covariance matrices using factor variances
        # And compute conditional correlation matrices
        cov_mats = np.zeros((self.n_obs, self.n_assets, self.n_assets))
        conditional_variances = np.zeros((self.n_obs, n_factors))
        correlation_matrix = np.zeros_like(cov_mats)

        for t in range(self.n_obs):
            factor_vars = np.array([m.conditional_volatility[t]**2 for m in garch_models])
            conditional_variances[t, :] = factor_vars  # salva varianze condizionali
            Ht = np.diag(factor_vars)
            cov_mats[t] = V @ P_loadings @ Delta_sqrt @ Ht @ Delta_sqrt @ P_loadings.T @ V

            cov_t = cov_mats[t]
            stddev = np.sqrt(np.diag(cov_t))
            D_inv = np.diag(1.0 / stddev)
            correlation_matrix[t] = D_inv @ cov_t @ D_inv      
            
        # 9. Select truncated factors and their conditional variances
        factors_used = factors[:, :n_factors]
        cond_vars = np.column_stack([m.conditional_volatility**2 for m in garch_models])

        # 10. Compute final log-likelihood
        ll = ogarch_loglikelihood(factors_used, cond_vars)
        
        time_seconds = round(time.time()-start_time, ndigits=2)
        self.model_type = 'OGARCH'
        print(f"{self.model_type} fitted in {time_seconds}s | LL: {-ll:.1f}")
        
        # 12. Store results
        self.models = {
            'cov_matrices': cov_mats,
            'garch_models': garch_models,
            'n_factors': n_factors,
            'V': V,
            'Delta': Delta,
            'Delta_sqrt': Delta_sqrt,
            'Loadings': P_loadings,
            'pca': pca,
            'log_likelihood': ll,
            'correlation_matrix': correlation_matrix,
            'explained': explained,
            'time_seconds': time_seconds,
            'conditional_variances': conditional_variances,
        }   

        self.fitted = True

        # 13. Compute standardized residuals
        standardized_residuals = np.zeros_like(residuals)

        for t in range(self.n_obs):
            cov_t = cov_mats[t]
            try:
                stddev = np.sqrt(np.diag(cov_t))
                if np.any(stddev <= 0) or np.any(np.isnan(stddev)):
                    standardized_residuals[t] = np.nan
                else:
                    D_inv = np.diag(1.0 / stddev)
                    standardized_residuals[t] = D_inv @ residuals[t]
            except Exception:
                standardized_residuals[t] = np.nan

        self.models['standardized_residuals'] = standardized_residuals

        return self.models

    def _plot_pca_components(self):
        """
        Creates interactive visualizations of PCA components for the OGARCH model.
        Returns a Plotly figure with 3 subplots:
        1. Explained variance
        2. Asset loadings
        3. Factor time series
        
        Returns:
            plotly.graph_objects.Figure: Interactive visualization of PCA components
        """
        if self.model_type != 'OGARCH':
            raise ValueError("PCA components visualization is only available for OGARCH model")
        
        # Extract data from the model
        pca = self.models['pca']
        loadings = self.models['Loadings']
        standardized_returns = (self.returns - self.returns.mean(axis=0)) / self.returns.std(axis=0)
        factors = pca.transform(standardized_returns)
        explained_variance = self.models['explained']
        n_factors = self.models['n_factors']
        
        # Create figure with subplots
        fig = make_subplots(
            rows=2, cols=2,
            specs=[[{"type": "bar"}, {"type": "heatmap"}],
                [{"colspan": 2}, None]],
            subplot_titles=(
                "PCA Explained Variance by Factor", 
                "PCA Loadings (Asset Weights)",
                "Factor Time Series"
            ),
            horizontal_spacing=0.1,
            vertical_spacing=0.15
        )
        
        # 1. Explained variance bar chart
        fig.add_trace(
            go.Bar(
                x=[f"Factor {i+1}" for i in range(n_factors)],
                y=explained_variance[:n_factors],
                name="Explained Variance",
                marker_color='#1f77b4',
                hovertemplate="%{x}: %{y:.1%} variance<extra></extra>"
            ),
            row=1, col=1
        )
        
        # 2. Loadings heatmap
        fig.add_trace(
            go.Heatmap(
                z=loadings,
                x=[f"Factor {i+1}" for i in range(n_factors)],
                y=self.names,
                colorscale='RdBu',
                zmid=0,
                colorbar=dict(title="Loading Weight"),
                hoverongaps=False,
                hovertemplate="Asset: %{y}<br>Factor: %{x}<br>Loading: %{z:.3f}<extra></extra>"
            ),
            row=1, col=2
        )
        
        # 3. Factor time series
        colors = px.colors.qualitative.Plotly
        for i in range(n_factors):
            fig.add_trace(
                go.Scatter(
                    x=self.dates,
                    y=factors[:, i],
                    name=f"Factor {i+1}",
                    mode='lines',
                    line=dict(color=colors[i % len(colors)]),
                    hovertemplate="Date: %{x}<br>Value: %{y:.3f}<extra></extra>"
                ),
                row=2, col=1
            )
        
        # Update layout
        fig.update_layout(
            height=900,
            width=1200,
            title_text="PCA Component Analysis",
            hovermode="x unified",
            showlegend=True,
            template="plotly_white",
            margin=dict(l=50, r=50, b=50, t=100, pad=4)
        )
        
        # Customize axes
        fig.update_yaxes(title_text="Explained Variance", row=1, col=1, tickformat=".0%")
        fig.update_xaxes(title_text="PCA Factors", row=1, col=1)
        fig.update_xaxes(title_text="Date", row=2, col=1)
        fig.update_yaxes(title_text="Factor Value", row=2, col=1)
        
        # Add annotations
        fig.add_annotation(
            x=0.5, y=1.1,
            xref="paper", yref="paper",
            text="OGARCH Model - Principal Component Analysis",
            showarrow=False,
            font=dict(size=16))
        
        return fig
        
    def _fit_univariate_garch(self, returns, p=1, q=1):
        """Fit a univariate GARCH(p,q) model to a single asset's returns."""
        returns *= 10
        model = arch_model(returns, vol='Garch', p=p, q=q)
        res = model.fit(disp='off')

        return res, {
            'params': res.params,
            'std_residuals': res.resid / res.conditional_volatility,
            'conditional_volatility': res.conditional_volatility,
            'residuals': res.resid,
            'model': res,
            'log_likelihood': res.loglikelihood,
            'aic': res.aic,
            'bic': res.bic
        }

    def dcc_model_fit(self):
        """
        Fit a DCC-GARCH model to the multivariate returns data.
        """
        # Start timing
        start_time = time.time()

        # === Begin fitting procedure ===
        univariate_params = []
        std_residuals = np.zeros_like(self.returns)
        D = np.zeros((self.n_obs, self.n_assets))
        garch_models = []

        # 1. Fit univariate GARCH to each asset
        for i in range(self.n_assets):
            garch_model, dict_res = self._fit_univariate_garch(self.returns[:, i])
            univariate_params.append(dict_res['params'])
            std_residuals[:, i] = dict_res['std_residuals']
            D[:, i] = dict_res['conditional_volatility']  # conditional volatility = sqrt of conditional variance
            garch_models.append(garch_model)

        # 2. Estimate constant correlation matrix R
        R = np.corrcoef(std_residuals, rowvar=False)

        # 3. Estimate DCC parameters (α, β)
        correlation_matrix = np.zeros((self.n_obs, self.n_assets, self.n_assets))

        # 4. Log-likelihood for DCC model
        def dcc_loglikelihood(params, std_residuals, R):
            alpha, beta = params
            if alpha + beta >= 1 or alpha < 0 or beta < 0:
                return 1e6  # Enforce stationarity

            ll = 0
            Qt = R.copy()

            for t in range(1, self.n_obs):
                eta = std_residuals[t - 1]
                Qt = (1 - alpha - beta) * R + alpha * np.outer(eta, eta) + beta * Qt
                inv_diag = np.diag(1 / np.sqrt(np.diag(Qt)))
                Rt = inv_diag @ Qt @ inv_diag
                correlation_matrix[t] = Rt
                ll += -0.5 * (np.log(np.linalg.det(Rt)) + eta.T @ np.linalg.inv(Rt) @ eta)

            if not np.all(np.linalg.eigvals(Qt) > 0):  # Ensure Qt is positive definite
                return 1e6

            return -ll

        # 5. Optimize DCC parameters with constraints
        initial_params = [0.05, 0.80]  # Alpha, Beta
        bounds = [(0, 0.2), (0.5, 0.99)]  # Bounds for alpha and beta
        constraints = {'type': 'ineq', 'fun': lambda x: 0.999 - x[0] - x[1]}  # α + β < 1
        result = minimize(
            lambda p: dcc_loglikelihood(p, std_residuals, R),
            initial_params,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )

        alpha, beta = result.x

        # 6. Rebuild covariance matrices Σ_t = D_t * R_t * D_t
        covariance_series = np.zeros_like(correlation_matrix)
        for t in range(1, self.n_obs):
            D_t = np.diag(D[t])
            covariance_series[t] = D_t @ correlation_matrix[t] @ D_t

        # 7. Compute conditional variances from D (which holds conditional volatilities)
        conditional_variance = D**2  # square of conditional volatility

        time_seconds = round(time.time() - start_time, ndigits=2)
        self.model_type = 'DCC'
        print(f"{self.model_type} fitted in {time_seconds}s | LL: {-result.fun:.1f}")

        # 8. Store all model outputs, including conditional variances and covariance matrices
        self.models = {
            'univariate_params': univariate_params,
            'garch_models': garch_models,
            'alpha': alpha,
            'beta': beta,
            'R': R,
            'Q_bar': R.copy(),
            'Qt_last': R.copy(),
            'correlation_matrix': correlation_matrix,
            'covariance_matrix': covariance_series,
            'conditional_variance': conditional_variance,
            'standardized_residuals': std_residuals,
            'D': D,
            'log_likelihood': result.fun,
            'success': result.success,
            'time_seconds': time_seconds
        }

        self.fitted = True

        return self.models


    def ccc_model_fit(self):
        """
        CCC-GARCH model estimation
        """
        # Start timing
        start_time = time.time()

        # === Begin fitting procedure ===
        # 1. Estimate univariate GARCH models for each asset
        garch_models = []
        std_residuals = np.zeros((self.n_obs, self.n_assets))
        conditional_variance = np.zeros((self.n_obs, self.n_assets))
        
        for i in range(self.n_assets):
            # Fit GARCH model using arch package
            garch_model, dict_res = self._fit_univariate_garch(self.returns[:, i])
            garch_models.append(garch_model)
            
            # Handle potential division by zero or very small volatility
            vol = dict_res['conditional_volatility']
            vol[vol < 1e-8] = 1e-8  # Prevent division by zero or tiny values

            # Compute standardized residuals safely
            std_res = dict_res['std_residuals']
            std_res[np.isnan(std_res)] = 0
            std_res[np.isinf(std_res)] = 0
            std_residuals[:, i] = std_res

            # Store conditional variances
            conditional_variance[:, i] = vol ** 2
        
        # 2. Estimate constant correlation matrix using standardized residuals
        R = np.corrcoef(std_residuals, rowvar=False)

        # 3. Log-likelihood for normal CCC-GARCH
        def ccc_loglikelihood(R, std_residuals):
            """
            Compute CCC-GARCH log-likelihood
            """
            ll = 0
            
            # Correlation part
            R_inv = np.linalg.inv(R)
            log_det_R = np.log(np.linalg.det(R))
            
            for t in range(self.n_obs):
                eta_t = std_residuals[t]
                term1 = -0.5 * log_det_R
                term2 = -0.5 * (eta_t @ R_inv @ eta_t - eta_t @ eta_t)
                ll += term1 + term2
            
            # Add constant term
            ll -= (self.n_assets * self.n_obs / 2) * np.log(2 * np.pi)
            
            return -ll
            
        # 5. Choose log-likelihood
        ll = ccc_loglikelihood(R, std_residuals)

        # 6. Compute covariance matrices Σ_t = D_t * R * D_t for all t
        covariance_matrix = np.zeros((self.n_obs, self.n_assets, self.n_assets))
        for t in range(self.n_obs):
            D_t = np.diag(np.sqrt(conditional_variance[t]))
            covariance_matrix[t] = D_t @ R @ D_t

        print(R.shape)
        time_seconds = round(time.time() - start_time, ndigits=2)
        self.model_type = 'CCC'
        print(f"{self.model_type} fitted in {time_seconds}s | LL: {-ll:.1f}")

        # 7. Save results
        self.models = {
            'garch_models': garch_models,
            'correlation_matrix': R,
            'conditional_variance': conditional_variance,  # qui singular key come richiesto
            'covariance_matrix': covariance_matrix,
            'standardized_residuals': std_residuals,
            'log_likelihood': ll,
            'time_seconds': time_seconds,
            'success': True
        }

        self.fitted = True

        return self.models

        
    def plot_all_covariances_interactive(self, covariances, asset_names=None, dates=None):
        """
        Plot all covariances (i<j) in a single interactive plot with slider.

        Parameters:
        - covariances: np.array of shape (T, N, N)
        - asset_names: list of str, optional
        - dates: list/array of time points, optional
        """
        if covariances.ndim != 3 or covariances.shape[1] != covariances.shape[2]:
            raise ValueError("Input must be a 3D array of shape (T, N, N)")

        T, N, _ = covariances.shape
        if asset_names is None:
            asset_names = [f"Asset {i}" for i in range(N)]
        if dates is None:
            x_vals = np.arange(T)
        else:
            x_vals = dates

        fig = go.Figure()
        trace_ids = []  # indices of red markers

        for i in range(N):
            for j in range(i + 1, N):
                label = f"{asset_names[i]}, {asset_names[j]}"
                cov_series = covariances[:, i, j]
                fig.add_trace(go.Scatter(
                    x=x_vals,
                    y=cov_series,
                    mode='lines',
                    name=label
                ))
                # Red marker
                fig.add_trace(go.Scatter(
                    x=[x_vals[0]],
                    y=[cov_series[0]],
                    mode='markers',
                    marker=dict(color='red', size=8),
                    showlegend=False
                ))
                trace_ids.append(len(fig.data) - 1)

        # Slider steps
        steps = []
        for t in range(T):
            x_update = []
            y_update = []
            for i in range(N):
                for j in range(i + 1, N):
                    x_update.append([x_vals[t]])
                    y_update.append([covariances[t, i, j]])
            step = {
                "method": "restyle",
                "args": [{"x": x_update, "y": y_update}, trace_ids],
                "label": str(x_vals[t])[:10]  # trim if datetime
            }
            steps.append(step)

        fig.update_layout(
            title="All Conditional Covariances Over Time",
            xaxis_title='Time',
            yaxis_title='Covariance Value',
            sliders=[{
                "active": 0,
                "currentvalue": {"prefix": "Time: "},
                "pad": {"t": 40},
                "steps": steps
            }],
            height=600,
            width=1000
        )
        return fig

    def plot_all_variances_interactive(self, variances, asset_names=None, dates=None):
        """
        Plot all variances (i == j) in a single interactive plot with slider.

        Parameters:
        - data: np.array of shape (T, N, N)
        - asset_names: list of str, optional
        - dates: list/array of time points, optional
        """
        variances = np.array(variances)
        if variances.ndim != 2:
            raise ValueError("Input must be a 2D array of shape (T, N)")

        fig = go.Figure()

        for i, asset in enumerate(asset_names):
            fig.add_trace(go.Scatter(
                x=dates,
                y=variances[:, i],
                mode='lines',
                name=asset
            ))

        fig.update_layout(
            title='Conditional Variances Over Time',
            xaxis_title='Date',
            yaxis_title='Variance',
            template='plotly_white'
        )

        return fig

    def plot_all_correlations_interactive(self, correlation_matrices, asset_names, dates):
        """
        Plot interactive line plots of pairwise correlations over time.
        
        Parameters:
            correlation_matrices (np.ndarray): Array of shape (T, N, N)
            asset_names (List[str]): List of N asset names
            dates (List[datetime]): List of T dates
        Returns:
            go.Figure: Plotly figure
        """
        T, N, _ = correlation_matrices.shape
        fig = go.Figure()
        added = set()

        for i in range(N):
            for j in range(i + 1, N):
                pair_label = f"{asset_names[i]}-{asset_names[j]}"
                values = [correlation_matrices[t, i, j] for t in range(T)]

                fig.add_trace(go.Scatter(
                    x=dates,
                    y=values,
                    mode='lines',
                    name=pair_label,
                    line=dict(width=1.5),
                    hovertemplate=f"{pair_label}: %{{y:.2f}}<br>Date: %{{x|%Y-%m-%d}}<extra></extra>"
                ))
                added.add(pair_label)

        fig.update_layout(
            title="Forecasted Correlation Matrix Elements Over Time",
            xaxis_title="Date",
            yaxis_title="Correlation",
            yaxis=dict(range=[-1, 1]),
            legend_title="Asset Pairs",
            height=600,
            hovermode="x unified",
            template="plotly_white"
        )

        return fig


    def forecast(self, models, model_type, horizon: int = 1, **kwargs):
        """
        Perform multistep conditional covariance forecasts for the fitted model.
        
        Dispatches to the appropriate internal method depending on the model.
        """
        if not self.models:
            raise ValueError("First fit the model")
        
        match model_type:
            case 'CCC':
                return self._forecast_ccc(models, model_type, horizon, **kwargs)
            case 'DCC':
                return self._forecast_dcc(models, model_type, horizon, **kwargs)
            case 'BEKK' | 'Hadamard' | 'DBEKK' | 'SBEKK':
                return self._forecast_bekk(models, model_type, horizon, **kwargs)
            case 'DVECH' | 'SVECH':
                return self._forecast_vech(models, model_type, horizon, **kwargs)
            case 'OGARCH':
                return self._forecast_ogarch(models, model_type, horizon, **kwargs)
            case _:
                raise ValueError("Model type not supported")

    
    def _forecast_ccc(self, models, model_type, horizon: int = 1):
        """
        Forecast conditional covariance matrices using the CCC model.
        """
        # Ensure the model is fitted before forecasting
        if not self.fitted:
            raise ValueError("Fit model first")

        # Forecast variances from univariate GARCH models
        variance_forecasts = []

        for model in models['garch_models']:
            fcast = model.forecast(horizon=horizon)
            var = fcast.variance.iloc[-horizon:].values.flatten()  # Take last forecasted variance

            variance_forecasts.append(var)

        # Compute forecasted covariance matrices using CCC structure: Σ = D * R * D
        variance_forecasts = np.array(variance_forecasts).T  # Shape: [horizon, n_assets]
        forecasts = []
        
        R = models['correlation_matrix']     # Constant correlation matrix
        R_3d = np.repeat(R[None, :, :], horizon, axis=0)
        print(R_3d.shape)
    
        for t in range(horizon):
            D = np.diag(np.sqrt(variance_forecasts[t]))  # Diagonal matrix of std. devs
            cov = D @ R @ D
            forecasts.append(cov)

        return {
            'covariance': forecasts,
            'variance': variance_forecasts,
            'correlation': R_3d,
        }

    def _forecast_dcc(self, models, model_type, horizon: int = 1):
        """
        Forecast DCC-GARCH time-varying covariance matrices over multiple steps.
        """
        if not self.fitted:
            raise ValueError("Fit model first.")

        garch_models = models['garch_models']
        std_residuals = models['standardized_residuals']
        Q_bar = models['Q_bar']
        alpha, beta = models['alpha'], models['beta']
        Qt = models['Qt_last']
        n_assets = self.n_assets

        forecasts = []
        correlation_per_step = []
        variance_per_step = {}

        # 1. Forecast univariate variances
        for i, model in enumerate(garch_models):
            fcast = model.forecast(horizon=horizon)
            var_series = fcast.variance.iloc[-horizon:].values.flatten()
            variance_per_step[i] = var_series
        
        # 2 Recursive forecasting of Qt and Σ
        for h in range(horizon):
            # Build D_t+h from variances
            current_vars = [variance_per_step[i][h] for i in range(n_assets)]
            D = np.diag(np.sqrt(current_vars))

            # Update Qt
            if h == 0:
                eta = std_residuals[-1]  # last known standardized residual
                Qt = (1 - alpha - beta) * Q_bar + alpha * np.outer(eta, eta) + beta * Qt
            else:
                # For h > 1, use E[η η'] ≈ R_bar = Q_bar standardized
                Qt = Q_bar + beta * (Qt - Q_bar)

            # Standardize Qt to get Rt
            diag_q = np.sqrt(np.diag(Qt))
            Q_tilde_inv = np.diag(1 / diag_q)
            Rt = Q_tilde_inv @ Qt @ Q_tilde_inv
            Rt = np.clip(Rt, -1, 1)  # Optional: numerical safety

            # Save correlation forecast
            correlation_per_step.append(Rt)
            
            # Final covariance Σ_t+h
            sigma = D @ Rt @ D
            forecasts.append(sigma)

        # Format variance diagonals per step
        var_output = [np.diag(sigma) for sigma in forecasts]

        return {
            'covariance': forecasts,
            'variance': var_output,
            'correlation': correlation_per_step,
        }


    def _forecast_bekk(self, models, model_type, horizon: int = 1):
        """
        Forecast conditional covariance matrices using the fitted BEKK model.
        """
        if not self.fitted:
            raise ValueError("Fit the BEKK model first")

        # Extract model components
        C = models['C']
        alpha = models['alpha']
        beta = models['beta']
        returns = self.returns.to_numpy()
        last_eps = returns[-1]
        last_H = np.cov(returns.T)

        forecasts = []
        variance_per_step = []
        correlation_per_step = []

        if model_type == 'DBEKK':
            C_diag = np.diag(C)  # shape (n,)
            ht_diag = None

        for step in range(horizon):
            match model_type:
                case 'BEKK':
                    if step == 0:
                        eps_outer = np.outer(last_eps, last_eps)
                        H = C + alpha @ eps_outer @ alpha.T + beta @ last_H @ beta.T
                    else:
                        eps_outer = last_H
                        H = C + alpha @ eps_outer @ alpha.T + beta @ last_H @ beta.T
                    H = self._ensure_positive_definite(H)

                case 'DBEKK':
                    if step == 0:
                        eps_sq = last_eps ** 2
                        print(C_diag.shape)
                        ht_diag = C_diag + alpha * eps_sq + beta * np.diag(last_H)
                        print(ht_diag.shape)
                    else:
                        ht_diag = C_diag + (alpha + beta) * ht_diag
                    H = np.diag(ht_diag)


                case 'Hadamard' | 'SBEKK':
                    if step == 0:
                        eps_outer = np.outer(last_eps, last_eps)
                        H = C + alpha * eps_outer + beta * last_H
                    else:
                        eps_outer = last_H
                        H = C + alpha * eps_outer + beta * last_H
                    H = self._ensure_semi_positive_definite(H)

                case _:
                    raise ValueError("Unsupported BEKK model type")

            forecasts.append(H)
            variance_per_step.append(np.diag(H))

            # --- Correlation calculation ---
            stddev = np.sqrt(np.diag(H))
            D_inv = np.diag(1.0 / stddev)
            corr = D_inv @ H @ D_inv
            corr = np.clip(corr, -1, 1)  # for numerical stability
            correlation_per_step.append(corr)
            
            # Update state for next forecast step
            last_H = H
            last_eps = np.zeros_like(last_eps)  # unused from step 1+

        return {
            'variance': variance_per_step,
            'covariance': forecasts,
            'correlation': correlation_per_step,
        }


    def _forecast_vech(self, models, model_type, horizon: int = 1):
        """
        Forecast conditional covariance matrices using the fitted VECH, DVECH or SVECH model.
        Always returns full covariance matrices.
        """
        if not self.fitted:
            raise ValueError("Fit the VECH model first")

        def vech(matrix):
            return matrix[np.tril_indices_from(matrix)]

        def ivech(vector, n):
            mat = np.zeros((n, n))
            tril = np.tril_indices(n)
            mat[tril] = vector
            mat = mat + np.tril(mat, -1).T
            return mat

        # Extract model parameters
        C = models['C']
        alpha = models['alpha']
        beta = models['beta']
        returns = self.returns.to_numpy()
        n = self.n_assets
        d = int(n * (n + 1) / 2)

        # Initial values
        last_H = np.cov(returns.T)
        last_eps = returns[-1]
        forecasts = []
        variance_per_step = []

        for h in range(horizon):
            if model_type == 'DVECH':
                if h == 0:
                    eps_sq = last_eps ** 2
                    ht_diag = C + alpha * eps_sq + beta * np.diag(last_H)
                    print(ht_diag.shape)
                else:
                    ht_diag = C + beta * ht_diag
                H = np.diag(ht_diag)

            elif model_type == 'SVECH':
                # Work entirely in vech form
                if h == 0:
                    eps_t = np.outer(last_eps, last_eps)
                    ht_prev = last_H
                    ht = eps_t
                    ht_forecast = C + alpha * ht + beta * ht_prev
                    ht_forecast = vech(ht_forecast)
                else:
                    ht_forecast = ivech(ht_forecast, n)
                    ht_forecast = C + (alpha + beta) * ht_forecast
                    ht_forecast = vech(ht_forecast)

                H = ivech(ht_forecast, n)
                H = self._ensure_positive_definite(H)

            else:
                raise ValueError(f"Unsupported model_type: {model_type}")
            
            forecasts.append(H)
            variance_per_step.append(np.diag(H))

            '''correlation_per_step = []
            stddevs = np.sqrt(np.diag(H))
            denom = np.outer(stddevs, stddevs)
            R = H / denom
            R = np.clip(R, -1, 1)  # stabilità numerica
            correlation_per_step.append(R)'''

            # Update for next step
            last_H = H
            last_eps = np.zeros_like(last_eps)

        return {
            'variance': variance_per_step,
            'covariance': forecasts,
            #'correlation': correlation_per_step,
        }



    def _forecast_ogarch(self, models, model_type, horizon=5):
        """"
        Forecast conditional covariance matrices using the OGARCH model.
        """
        # Ensure the model is fitted before forecasting
        if not self.fitted:
            raise ValueError("Fit model first")

        # Extract model components
        garch_models = models['garch_models']
        pca = models['pca']
        n_factors = models['n_factors']
        V = models['V']
        P = models['Loadings']
        Delta_sqrt = models['Delta_sqrt']

        # Forecast factor variances for each step
        factor_forecasts = np.zeros((horizon, n_factors))
        for i, model in enumerate(garch_models):
            fcast = model.forecast(horizon=horizon)
            factor_forecasts[:, i] = fcast.variance.values[-1, :]

        # Reconstruct full covariance matrices from factor variances
        forecasts = []
        variance_per_step = []
        correlation_per_step = []

        for h in range(horizon):
            H = np.diag(factor_forecasts[h])
            cov = V @ P @ Delta_sqrt @ H @ Delta_sqrt @ P.T @ V
            forecasts.append(cov)
            variance_per_step.append(np.diag(cov))

            # Correlation matrix
            stddevs = np.sqrt(np.diag(cov))
            D_inv = np.diag(1.0 / stddevs)
            corr = D_inv @ cov @ D_inv
            corr = np.clip(corr, -1, 1)  # Ensure numerical stability
            correlation_per_step.append(corr)

        return {
            'covariance': forecasts,
            'variance': variance_per_step,
            'correlation': correlation_per_step
        }


    def plot_forecast(self, forecast_results):
        """
        Plots forecasted results, including full covariance matrix,
        individual elements, and variance forecasts.
        """
        # Ensure the model is fitted before forecasting
        if not self.fitted:
            raise ValueError("Fit and forecast model first")

        # Plot full covariance matrices over the forecast horizon
        self._plot_full_covariance(forecast_results)
        
        # Plot individual elements of the covariance matrix
        self._plot_individual_elements(forecast_results)
        
        # Plot forecasted variances for each asset
        self._plot_variance_forecast(forecast_results)


    def _plot_full_covariance(self, forecast_results, folder_name='Forecast Covariance'):
        """
        Plots the full covariance matrix for each forecast step and saves as images.
        """
        # Create folder to store plots
        if folder_name:
            folder_path = create_folder(folder_name)
        else:
            raise ValueError("Please specify a folder to save the images.")

        
        # Get covariance matrices and forecast horizon
        cov_matrices = forecast_results['covariance']

        # Plot each covariance matrix for the forecast horizon
        for h, cov in enumerate(cov_matrices, 1):
            fig = plt.figure(figsize=(self.n_assets*1.2, self.n_assets*1.2))
            sns.heatmap(
                cov, 
                annot=True, 
                fmt=".5f", 
                cmap="coolwarm", 
                center=0,
                cbar_kws={'label': 'Covariance'},
                xticklabels=self.names,
                yticklabels=self.names
            )
            plt.title(f"{self.model_type}: {h}-step Forecast")
            plt.savefig(os.path.join(folder_path, f"covariance_forecast_{h}_{self.model_type}.png"))
            plt.close()

    def _plot_forecast_interactive(self, forecast_results):
        """
        Creates interactive visualizations of forecasted covariances and variances.
        
        Args:
            forecast_results (dict): Dictionary containing forecast results from the forecast() method
            
        Returns:
            plotly.graph_objects.Figure: Interactive visualization of forecasts
        """
        # Extract forecast data
        cov_forecasts = forecast_results['covariance']
        var_forecasts = forecast_results['variance']
        horizon = len(cov_forecasts)
        
        # Create figure with subplots
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=(
                f"Forecasted Covariance Matrix Elements (Horizon = {horizon})",
                "Forecasted Variances by Asset"
            ),
            vertical_spacing=0.15
        )
        
        # 1. Plot covariance matrix elements (upper triangle only)
        for i in range(self.n_assets):
            for j in range(i, self.n_assets):
                cov_series = [cov[i,j] for cov in cov_forecasts]
                name = f"Cov({self.names[i]},{self.names[j]})"
                
                fig.add_trace(
                    go.Scatter(
                        x=list(range(1, horizon+1)),
                        y=cov_series,
                        name=name,
                        mode='lines+markers',
                        visible='legendonly' if i != j else True,
                        hovertemplate=f"{name}<br>Horizon: %{{x}}<br>Covariance: %{{y:.4f}}<extra></extra>"
                    ),
                    row=1, col=1
                )
        
        # 2. Plot variance forecasts
        for i in range(self.n_assets):
            var_series = [var[i] for var in var_forecasts]
            
            fig.add_trace(
                go.Scatter(
                    x=list(range(1, horizon+1)),
                    y=var_series,
                    name=f"Var({self.names[i]})",
                    mode='lines+markers',
                    hovertemplate=f"Var({self.names[i]})<br>Horizon: %{{x}}<br>Variance: %{{y:.4f}}<extra></extra>"
                ),
                row=2, col=1
            )
        
        # Update layout
        fig.update_layout(
            height=800,
            width=1000,
            title_text=f"{self.model_type} Model Forecasts",
            hovermode="x unified",
            showlegend=True,
            template="plotly_white",
            margin=dict(l=50, r=50, b=50, t=100, pad=4),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        
        # Customize axes
        fig.update_xaxes(title_text="Forecast Horizon", row=1, col=1)
        fig.update_yaxes(title_text="Covariance Value", row=1, col=1)
        fig.update_xaxes(title_text="Forecast Horizon", row=2, col=1)
        fig.update_yaxes(title_text="Variance Value", row=2, col=1)
        
        # Add annotation
        fig.add_annotation(
            x=0.5, y=1.1,
            xref="paper", yref="paper",
            text=f"{self.model_type} Model Forecast Analysis",
            showarrow=False,
            font=dict(size=16))
        
        return fig
        
    def _plot_garch_parameters_interactive(self):
        """Interactive plot of GARCH parameters (alpha and beta) for all model types"""
        params = []
        
        # Handle different model types
        if self.model_type in ['DCC', 'CCC', 'OGARCH']:
            # Models with individual GARCH models
            for i, model in enumerate(self.models.get('garch_models', [])):
                params.append({
                    'Factor': f'Factor {i+1}',
                    'Alpha': model.params.get('alpha1', np.nan),
                    'Beta': model.params.get('beta1', np.nan),
                    'Alpha+Beta': model.params.get('alpha1', 0) + model.params.get('beta1', 0)
                })
        
        elif self.model_type in ['BEKK', 'DBEKK', 'SBEKK', 'Hadamard']:
            # BEKK-type models - use the A and B matrices
            A = self.models.get('A', np.nan)
            B = self.models.get('B', np.nan)
            
            if isinstance(A, np.ndarray) and A.ndim == 2:
                for i in range(A.shape[0]):
                    for j in range(A.shape[1]):
                        params.append({
                            'Factor': f'A[{i},{j}]',
                            'Alpha': A[i,j],
                            'Beta': B[i,j] if isinstance(B, np.ndarray) else np.nan,
                            'Alpha+Beta': A[i,j] + (B[i,j] if isinstance(B, np.ndarray) else 0)
                        })
        
        elif self.model_type in ['VECH', 'DVECH', 'SVECH']:
            # VECH-type models - use alpha and beta parameters
            alpha = self.models.get('alpha', np.nan)
            beta = self.models.get('beta', np.nan)
            
            if isinstance(alpha, (np.ndarray, list)):
                for i, (a, b) in enumerate(zip(alpha, beta)):
                    params.append({
                        'Factor': f'Param Set {i+1}',
                        'Alpha': a,
                        'Beta': b,
                        'Alpha+Beta': a + b
                    })
            else:
                params.append({
                    'Factor': 'Main',
                    'Alpha': alpha,
                    'Beta': beta,
                    'Alpha+Beta': alpha + beta
                })
        
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        if not params:
            return go.Figure(layout={'title': 'No GARCH parameters available for this model type'})
        
        df = pd.DataFrame(params)
        
        fig = px.scatter(df, x='Alpha', y='Beta', color='Factor',
                        hover_data=['Alpha+Beta'],
                        title=f'{self.model_type} Model Parameters',
                        labels={'Alpha': 'α (Reaction to Shocks)', 
                            'Beta': 'β (Persistence)'})
        
        # Add stability boundary line (α + β < 1)
        fig.add_shape(type='line', x0=0, y0=1, x1=0.5, y1=0.5,
                    line=dict(color='red', dash='dash'),
                    name='Stability Boundary')
        
        fig.update_layout(
            template='plotly_white',
            hovermode='closest'
        )
        
        return fig

    def evaluate_losses_all_models(self, H_all_models: list, Sigma_list: list, metrics=['mse', 'mae', 'qlike']) -> dict:
        """
        Evaluate losses for all models over all time points.

        Parameters:
            H_all_models: list of length M, each element is a list/array of forecasts (length T)
            Sigma_list: list/array of realized covariance matrices of length T
            metrics: list of metrics to calculate

        Returns:
            Dictionary with keys as metric names, values as 2D arrays (T x M) of losses
        """
        M = len(H_all_models)
        T = len(Sigma_list)

        losses = {metric: np.zeros((T, M)) for metric in metrics}

        for m, H_list in enumerate(H_all_models):
            for t in range(T):
                H = H_list[t]
                Sigma = Sigma_list[t]
                if 'mse' in metrics:
                    losses['mse'][t, m] = self.mse_loss(H, Sigma)
                if 'mae' in metrics:
                    losses['mae'][t, m] = self.mae_loss(H, Sigma)
                if 'qlike' in metrics:
                    losses['qlike'][t, m] = self.qlike_loss(H, Sigma)

        mean_losses = {metric: np.mean(values, axis=0) for metric, values in losses.items()}

        return mean_losses, losses
        
    def mse_loss(self, H: np.ndarray, Sigma: np.ndarray) -> float:
        diff = H - Sigma
        return np.mean(diff**2)

    def mae_loss(self, H: np.ndarray, Sigma: np.ndarray) -> float:
        diff = np.abs(H - Sigma)
        return np.mean(diff)

    def qlike_loss(self, H: np.ndarray, Sigma: np.ndarray) -> float:
        try:
            k = H.shape[0]

            # Stabilizzazione
            eps = 1e-8
            Sigma = (Sigma + Sigma.T) / 2
            H = (H + H.T) / 2
            Sigma += eps * np.eye(k)
            H += eps * np.eye(k)

            Sigma_inv = np.linalg.pinv(Sigma)
            product = Sigma_inv @ H

            # Evita valori negativi o troppo piccoli
            term1 = np.trace(product)
            sign, logdet = np.linalg.slogdet(product)

            if not np.isfinite(term1) or not np.isfinite(logdet) or sign <= 0:
                return 1e6  # fallback ad alto errore ma non infinito

            return term1 - logdet - k

        except Exception as e:
            print("Errore in qlike_loss:", e)
            return 1e6

    
    def build_comparison_df(self, mean_losses, model_names, mcs_func, losses, p_values, alpha=0.05):
        """
        Crea un DataFrame per la visualizzazione MCS con tutti i modelli e metriche.

        Parameters:
            mean_losses_dict: output di evaluate_losses_all_models()
            model_names: nomi dei modelli (stessa lunghezza di ogni vettore loss)
            mcs_func: funzione MCS da eseguire, deve restituire indici dei modelli nel set
            benchmark_name: nome del modello di riferimento

        Returns:
            DataFrame con le colonne richieste per plot_comparison_for_mcs()
        """
        rows = []
        for metric in mean_losses:
            metric_vals = mean_losses[metric]

            for i, val in enumerate(metric_vals):
                model_name = model_names[i]
                p_val = p_values.get(model_name, None)
                in_mcs = (p_val is not None) and (p_val > alpha)

                rows.append({
                    'Model': model_name,
                    'Metric': metric,
                    'Value': val,
                    'P_Value': p_val,
                    'In_MCS': in_mcs
                })

        return pl.DataFrame(rows)

    def extract_mcs_results(self, mcs: ModelConfidenceSet) -> pd.DataFrame:
        # Forza calcolo se non fatto
        if mcs.pvalues is None:
            mcs.compute()

        # Recupera modelli eliminati in ordine
        excluded = mcs.excluded.astype(int) - 1
        m0 = mcs.losses.shape[1]

        # Crea array con NaN
        pvals_fixed = np.full(m0, np.nan)

        # Assegna i p-value alle posizioni corrette
        for i, model_idx in enumerate(excluded):
            pvals_fixed[model_idx] = mcs.pvalues[i]

        # Il modello non escluso (ultimo rimasto)
        all_indices = np.arange(m0)
        last_model = np.setdiff1d(all_indices, excluded)
        if len(last_model) == 1:
            pvals_fixed[last_model[0]] = 1.0  # assegna p-value 1

        # Crea dataframe
        status = np.where(pvals_fixed >= mcs.alpha, "included", "excluded")
        df = pd.DataFrame({
            "model": mcs.model_names,
            "pvalue": pvals_fixed,
            "status": status
        })
        df.set_index("model", inplace=True)
        return df

    def evaluate_models_mcs(self, model, H_all_models, Sigma_list, model_names, q = 'cov'):
        if q == 'cov':
            metrics = ['mse', 'mae', 'qlike']
        else:
            metrics = ['mse', 'mae']
        
        mean_losses, full_losses = model.evaluate_losses_all_models(H_all_models, Sigma_list, metrics=metrics)

        all_dfs = []
        all_mcs_results = {}

        for metric in metrics:
            losses_metric = full_losses[metric]
            # Filter valid columns (no NaN, non-constant)
            valid_cols = ~np.isnan(losses_metric).any(axis=0) & (losses_metric.std(axis=0) > 1e-8)
            losses_metric_valid = losses_metric[:, valid_cols]
            model_names_valid = [name for i, name in enumerate(model_names) if valid_cols[i]]

            # Calcola MCS
            mcs = ModelConfidenceSet(losses_metric_valid, n_boot=5000, alpha=0.05, show_progress=False)
            mcs.compute()
            results = mcs.results()

            # P-values dict
            p_values_dict = {model: mcs.pvalues[i] for i, model in enumerate(model_names_valid)}

            # Modelli inclusi nel MCS (status == 'included')
            included_models = results.index[results['status'] == 'included'].tolist()
            included_model_names = [model_names_valid[i-1] for i in included_models]

            # Dummy function da passare a build_comparison_df per segnare modelli inclusi
            def dummy_mcs_func(loss_matrix_inner):
                name_to_index = {name: i for i, name in enumerate(model_names)}
                return [name_to_index[name] for name in included_model_names if name in name_to_index]

            # Crea dataframe confronto per questo metric
            df = model.build_comparison_df(
                {metric: mean_losses[metric]},
                model_names,
                dummy_mcs_func,
                losses={metric: full_losses[metric]},
                p_values=p_values_dict
            )
            all_dfs.append(df)
            all_mcs_results[metric] = {
                "mcs_table": results,
                "included_models": included_model_names,
                "p_values": p_values_dict
            }

        # Concatena tutto
        comparison_df = pl.concat(all_dfs)
        return comparison_df, all_mcs_results

    def plot_comparison_for_mcs(self, comparison_df, metric='mse'):
        """
        Visualize MCS model comparison results (no benchmark).
        
        Parameters:
        - comparison_df: DataFrame with columns ['Model', 'Metric', 'Value', 'P_Value', 'In_MCS']
        - metric: the loss metric to visualize (e.g., 'mse', 'qlike')
        """
        # Filter by selected metric
        df = comparison_df.filter(pl.col('Metric') == metric)

        # Color scheme: green if model is in MCS, red otherwise
        colors = np.where(df['In_MCS'].to_list(), 'green', 'red')

        # Safe formatting of p-values (handle None)
        p_text = [
            f"p={p:.3f}" if p is not None else "p=N/A"
            for p in df['P_Value'].to_list()
        ]

        fig = go.Figure()

        # Add bars for models
        fig.add_trace(go.Bar(
            x=df['Model'].to_list(),
            y=df['Value'].to_list(),
            text=p_text,
            textposition='auto',
            marker_color=colors
        ))

        fig.update_layout(
            title=f"MCS Model Comparison - {metric.upper()}",
            yaxis_title=metric.upper(),
            yaxis_type="log",
            xaxis_title="Model",
            template="plotly_white"
        )

        return fig