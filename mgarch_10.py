# mgarch_presentation.py
import sure_functions
import class_mgarch
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
from datetime import datetime
import polars as pl
from model_confidence_set import ModelConfidenceSet

def create_presentation():
    # --- Data Preparation ---
    all_currencies = ['EURUSD=X', 'GBPUSD=X', 'USDJPY=X', 'AUDUSD=X', 'NZDUSD=X', 
                     'USDCAD=X', 'USDCHF=X', 'USDHKD=X', 'USDSGD=X', 'USDKRW=X']
    
    currency_groups = {
        '2_pairs': ['EURUSD=X', 'GBPUSD=X'],
        '3_pairs': ['EURUSD=X', 'GBPUSD=X', 'USDJPY=X'],
        '5_pairs': ['EURUSD=X', 'GBPUSD=X', 'USDJPY=X', 'AUDUSD=X', 'NZDUSD=X'],
        '10_pairs': all_currencies
    }
    
    # Training data (full dataset)
    log_returns_df = sure_functions.get_currency_pairs(
        all_currencies, 
        start_date=datetime(2014, 1, 1), 
        end_date=datetime(2022, 12, 31)
    )
    
    # Test data for evaluation (full dataset)
    eval_log_returns_df = sure_functions.get_currency_pairs(
        all_currencies,
        start_date=datetime(2023, 1, 1),
        end_date=datetime(2023, 2, 1)
    )
    
    # Prepare dates for forecast visualization
    dates = eval_log_returns_df['Date'].to_list()
    out_of_sample_dates = [d for d in dates if d >= datetime(2023, 1, 1) and d <= datetime(2023, 2, 1)]
    total_days = len(out_of_sample_dates)
    
    # Initialize models for each group
    models_groups = {}
    forecasts_groups = {}
    results_groups = {}
    visualizations = {}
    
    for group_name, currencies in currency_groups.items():
        print(f"\nProcessing {group_name}: {currencies}")
        
        visualizations[group_name] = {}

        # Filter data for this group
        group_returns = log_returns_df[['Date'] + currencies]
        model = class_mgarch.MGARCH(group_returns)
        
        # Define models to fit per group
        model_config = {
            '10_pairs': ['CCC', 'DCC', 'OGARCH'],
            '5_pairs': ['DVECH', 'SVECH', 'DBEKK', 'SBEKK', 'OGARCH', 'CCC', 'DCC'],
            'default':  ['DVECH', 'SVECH', 'BEKK', 'SBEKK', 'Hadamard', 'DBEKK', 'OGARCH', 'CCC', 'DCC']
        }

        # Calculate realized covariance matrices
        returns_eval = eval_log_returns_df.select(currencies).to_numpy()
        window_size = 5
        Sigma_list = []
        for i in range(window_size, len(returns_eval)):
            window_data = returns_eval[i-window_size:i]
            Sigma = np.cov(window_data.T)
            Sigma_list.append(Sigma)
        
        
        model_list = model_config.get(group_name, model_config['default'])
        models = {}
        for name in model_list:
            try:
                match name:
                    case 'DVECH' | 'SVECH':
                        models[name] = model.vech_model_fit(model_type=name)
                    case 'BEKK' | 'SBEKK' | 'Hadamard' | 'DBEKK':
                        models[name] = model.bekk_model_fit(model_type=name)
                    case 'OGARCH':
                        models[name] = model.ogarch_model_fit()
                    case 'CCC':
                        models[name] = model.ccc_model_fit()
                    case 'DCC':
                        models[name] = model.dcc_model_fit()
            except Exception as e:
                print(f"⚠️ Model fitting failed: {name} on {group_name} → {e}")
        
        forecasts = {}
        H_all_models_variance = []
        H_all_models_covariance = []
        H_all_models_correlation = []
        # Generate forecasts
        for name, res in models.items():
            print(f"Generating forecast for {name} on {group_name}")
            forecasts[name] = model.forecast(
                models = res,
                model_type = name, 
                horizon = total_days
            )
        
        # Plot covariance
        model_list_cov = []
        for name, forecast in forecasts.items():
            asset_names = [c.replace('=X', '') for c in currencies]
            match name: 
                case 'SVECH' | 'BEKK' | 'SBEKK' | 'Hadamard' | 'OGARCH' | 'CCC' | 'DCC': 
                        cond_cov = np.array(forecast['covariance']) # shape (T, N, N)
                        if model_list != ['DVECH', 'SVECH', 'BEKK', 'SBEKK', 'Hadamard', 'DBEKK', 'OGARCH', 'CCC', 'DCC']: 
                            covariance_fig = model.plot_all_covariances_interactive(
                                cond_cov,
                                asset_names=asset_names,
                                dates=out_of_sample_dates
                            )

                            visualizations[group_name][f"all_covariances_{name}"] = covariance_fig
                        model_list_cov.append(name)
                        H_all_models_covariance.append(cond_cov[window_size:])
                        

            # Plot variance
            cond_var = np.array(forecast['variance'])
            variance_fig = model.plot_all_variances_interactive(
                cond_var,
                asset_names=asset_names,
                dates=out_of_sample_dates
            )
            
            visualizations[group_name][f"variances_{name}"] = variance_fig

            H_all_models_variance.append(cond_var[window_size:])

            # Plot Correlation
            if 'correlation' in forecast and name != 'DVECH':
                print(name)
                cond_corr = np.array(forecast['correlation'])
                correlation_fig = model.plot_all_correlations_interactive(
                    cond_corr,
                    asset_names=asset_names,
                    dates=out_of_sample_dates
                )

                visualizations[group_name][f"correlations_{name}"] = correlation_fig

                H_all_models_correlation.append(cond_corr[window_size:])

        
        model_names = list(forecast.keys())

        comparison_df_covariance, mcs_results_covariance = model.evaluate_models_mcs(model, H_all_models_covariance, Sigma_list, model_list_cov)
        comparison_df_variance, mcs_results_variance = model.evaluate_models_mcs(model, H_all_models_variance, Sigma_list, model_list, q='var')
        comparison_df_correlation, mcs_results_correlation = model.evaluate_models_mcs(model, H_all_models_variance, Sigma_list, model_list, q='cor')

        print(mcs_results_correlation)
        # Store results for this group
        models_groups[group_name] = models
        forecasts_groups[group_name] = forecasts
        results_groups[group_name] = {
            'Sigma_list': Sigma_list,
            'n_assets': len(currencies),
            'comparison_df_variance': comparison_df_variance,
            'comparison_df_covariance': comparison_df_covariance,
            'comparison_df_correlation': comparison_df_correlation,
            'mcs_results_variance': mcs_results_variance,
            'mcs_results_covariance': mcs_results_covariance,
            'mcs_results_correlation': mcs_results_correlation,
            'model_names': model_names
        }
     
        n_assets = results_groups[group_name]['n_assets']
        currencies = currency_groups[group_name]
        
        # 1. Returns Plot with distinct colors
        color_map = {
            'EURUSD=X': '#1f77b4',
            'GBPUSD=X': '#ff7f0e',
            'USDJPY=X': '#2ca02c',
            'AUDUSD=X': '#d62728',
            'NZDUSD=X': '#9467bd',
            'USDCAD=X': '#8c564b',
            'USDCHF=X': '#e377c2',
            'USDHKD=X': '#7f7f7f',
            'USDSGD=X': '#bcbd22',
            'USDKRW=X': '#17becf'
        }
        
        returns_fig = go.Figure()
        for col in currencies:
            returns_fig.add_trace(go.Scatter(
                x=log_returns_df['Date'],
                y=log_returns_df[col],
                name=col.replace('=X', ''),
                mode='lines',
                line=dict(width=1, color=color_map[col])
            ))
        returns_fig.update_layout(
            title=f'Daily Log Returns ({n_assets} pairs)',
            xaxis_title='Date',
            yaxis_title='Log Return',
            xaxis=dict(autorange=True),
            yaxis=dict(autorange=True),
            height=400,
            hovermode='x unified'
        )
        
        # 2. Parameter Comparison Table
        params_data = []
        for name, res in models.items():
            loglike = f"{res.get('log_likelihood', float('nan')):.2f}"
            time_sec = res.get('time_seconds', 'N/A')

            def fmt(x):
                if isinstance(x, (list, np.ndarray)):
                    x = np.array(x)
                    if x.size == 1:
                        return f"{x.item():.5f}"
                    elif x.shape == (1,) or x.shape == ():
                        return f"{x.flatten()[0]:.5f}"
                    else:
                        return np.array2string(x, formatter={'float_kind':lambda x: "%.5f" % x})
                elif isinstance(x, float):
                    return f"{x:.5f}"
                else:
                    return str(x)
                
            match name:
                case "OGARCH":
                    loadings = res['Loadings']
                    if isinstance(loadings, (list, np.ndarray)):
                        n_factors = np.shape(loadings)[1] if len(np.shape(loadings)) > 1 else len(loadings)
                    else:
                        n_factors = "?"
                    alpha_fmt = f"n_factors {n_factors}"
                    beta_fmt = "N/A"

                case "CCC":
                    alpha_fmt, beta_fmt = "N/A", "N/A"

                case _:
                    alpha_fmt = fmt(res['alpha'])
                    beta_fmt = fmt(res['beta'])

            params_data.append([name, alpha_fmt, beta_fmt, loglike, time_sec])


if __name__ == "__main__":
    create_presentation()
    