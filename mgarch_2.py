from datetime import datetime
import sure_functions
import class_mgarch
import numpy as np
import polars as pl
from model_confidence_set import ModelConfidenceSet
import diagnostic
import pandas as pd

# Get currency names
all_currencies = symbols = ['EURUSD=X', 'GBPUSD=X', 'USDJPY=X', 'AUDUSD=X', 'NZDUSD=X', 
                     'USDCAD=X', 'USDCHF=X', 'USDHKD=X', 'USDSGD=X', 'USDKRW=X']

# Get the log returns of all currency pairs, train data
log_returns_df = sure_functions.get_currency_pairs(all_currencies, 
                                                      start_date=datetime(2014, 1, 1), 
                                                      end_date=datetime(2022, 12, 31))

# Prepare test data
eval_log_returns_df = sure_functions.get_currency_pairs(
    all_currencies,
    start_date=datetime(2023, 1, 1),
    end_date=datetime(2023, 2, 1))


start = datetime(2023, 1, 1)
end = datetime(2023, 2, 1)
dates = eval_log_returns_df['Date'].to_list()
out_of_sample_dates = [d for d in dates if d >= start and d <= end]
total_days = len(out_of_sample_dates)
'''
# Plot the log returns
sure_functions.hist_plot(log_returns_df, folder_name='Histogram')

# Check for stationarity
p_values = sure_functions.engle_arch_lb(log_returns_df)
print(p_values)

# Plot the ACF, PACF and Time Series
sure_functions.plot_acf_pacf_ts_qq(log_returns_df, folder_name='ACF_PACF_TS_QQ')
'''
# Create models based on the log returns and the distribution
model_2 = class_mgarch.MGARCH(log_returns_df)

#########

# Fit the DVECH model with the 'normal' distribution
results_dvech = model_2.vech_model_fit(model_type='DVECH')

diagnostic_dvech = diagnostic.Diagnostic(returns=log_returns_df, model=results_dvech, names=all_currencies)

ljung_df = diagnostic_dvech.ljung_box_test()
jb_df = diagnostic_dvech.jarque_bera_test()
arch_df = diagnostic_dvech.arch_test()

ljung_last_pvals = ljung_df.iloc[[-1]].T.reset_index()
ljung_last_pvals.columns = ['Asset', 'Ljung-Box p-value (lag max)']

jb_df['Asset'] = ['Asset_' + str(i) for i in jb_df['Asset']]
arch_df['Asset'] = ['Asset_' + str(i) for i in arch_df['Asset']]



combined_df = jb_df.merge(arch_df, on='Asset')
combined_df = combined_df.merge(ljung_last_pvals, on='Asset')
print(combined_df)
combined_df.to_csv(f"DVECH_diagnostic__summary_10.csv", index=False)

diagnostic_dvech.plot_residuals(save_dir='DVECH', n=10)
diagnostic_dvech.plot_correlation_heatmap(time_index=-1, save_dir='DVECH', n=10)

forecast_dvech = model_2.forecast(models = results_dvech,
                                    model_type= 'DVECH',
                                    horizon=total_days)
forecasted_covs_dvech = forecast_dvech['variance']
#model_2.plot_correlation()
#model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_dvech)

# Fit the SVECH model with the 'normal' distribution
results_svech = model_2.vech_model_fit(model_type='SVECH')

diagnostic_svech = diagnostic.Diagnostic(returns=log_returns_df, model=results_svech, names=all_currencies)

ljung_df = diagnostic_svech.ljung_box_test()
jb_df = diagnostic_svech.jarque_bera_test()
arch_df = diagnostic_svech.arch_test()

ljung_last_pvals = ljung_df.iloc[[-1]].T.reset_index()
ljung_last_pvals.columns = ['Asset', 'Ljung-Box p-value (lag max)']

jb_df['Asset'] = ['Asset_' + str(i) for i in jb_df['Asset']]
arch_df['Asset'] = ['Asset_' + str(i) for i in arch_df['Asset']]



combined_df = jb_df.merge(arch_df, on='Asset')
combined_df = combined_df.merge(ljung_last_pvals, on='Asset')
combined_df.to_csv(f"SVECH_diagnostic__summary_10.csv", index=False)

diagnostic_svech.plot_residuals(save_dir='SVECH', n=10)
diagnostic_svech.plot_correlation_heatmap(time_index=-1, save_dir='SVECH', n=10)

forecast_svech = model_2.forecast(models = results_svech,
                                    model_type = 'SVECH', 
                                    horizon = total_days)
forecasted_covs_svech = forecast_svech['variance']
#model_2.plot_correlation()
#model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_svech)

###########

# Fit the BEKK model
results_bekk = model_2.bekk_model_fit()
diagnostic_bekk = diagnostic.Diagnostic(returns=log_returns_df, model=results_bekk, names=all_currencies)

ljung_df = diagnostic_bekk.ljung_box_test()
jb_df = diagnostic_bekk.jarque_bera_test()
arch_df = diagnostic_bekk.arch_test()

ljung_last_pvals = ljung_df.iloc[[-1]].T.reset_index()
ljung_last_pvals.columns = ['Asset', 'Ljung-Box p-value (lag max)']

jb_df['Asset'] = ['Asset_' + str(i) for i in jb_df['Asset']]
arch_df['Asset'] = ['Asset_' + str(i) for i in arch_df['Asset']]



combined_df = jb_df.merge(arch_df, on='Asset')
combined_df = combined_df.merge(ljung_last_pvals, on='Asset')
combined_df.to_csv(f"BEKK_diagnostic__summary_3.csv", index=False)

diagnostic_bekk.plot_residuals(save_dir='BEKK', n=3)
diagnostic_bekk.plot_correlation_heatmap(time_index=-1, save_dir='BEKK', n=3)

forecast_bekk = model_2.forecast(
                models = results_bekk,
                model_type = 'BEKK', 
                horizon = total_days
            )
forecasted_covs_bekk = forecast_bekk['variance']
#model_2.plot_correlation()
#model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_bekk)

# Fit the SBEKK model
results_sbekk = model_2.bekk_model_fit(model_type='SBEKK')
diagnostic_sbekk = diagnostic.Diagnostic(returns=log_returns_df, model=results_sbekk, names=all_currencies)

ljung_df = diagnostic_sbekk.ljung_box_test()
jb_df = diagnostic_sbekk.jarque_bera_test()
arch_df = diagnostic_sbekk.arch_test()

ljung_last_pvals = ljung_df.iloc[[-1]].T.reset_index()
ljung_last_pvals.columns = ['Asset', 'Ljung-Box p-value (lag max)']

jb_df['Asset'] = ['Asset_' + str(i) for i in jb_df['Asset']]
arch_df['Asset'] = ['Asset_' + str(i) for i in arch_df['Asset']]



combined_df = jb_df.merge(arch_df, on='Asset')
combined_df = combined_df.merge(ljung_last_pvals, on='Asset')
combined_df.to_csv(f"SBEKK_diagnostic__summary_10.csv", index=False)

diagnostic_sbekk.plot_residuals(save_dir='SBEKK', n=10)
diagnostic_sbekk.plot_correlation_heatmap(time_index=-1, save_dir='SBEKK', n=10)

forecast_sbekk = model_2.forecast(
                models = results_sbekk,
                model_type = 'SBEKK', 
                horizon = total_days
            )
forecasted_covs_sbekk = forecast_sbekk['variance']
#model_2.plot_correlation()
#model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_sbekk)
'''
# Fit DBEKK model 
results_dbekk = model_2.bekk_model_fit(model_type='DBEKK')
diagnostic_dbekk = diagnostic.Diagnostic(returns=log_returns_df, model=results_dbekk, names=all_currencies)

ljung_df = diagnostic_dbekk.ljung_box_test()
jb_df = diagnostic_dbekk.jarque_bera_test()
arch_df = diagnostic_dbekk.arch_test()

ljung_last_pvals = ljung_df.iloc[[-1]].T.reset_index()
ljung_last_pvals.columns = ['Asset', 'Ljung-Box p-value (lag max)']

jb_df['Asset'] = ['Asset_' + str(i) for i in jb_df['Asset']]
arch_df['Asset'] = ['Asset_' + str(i) for i in arch_df['Asset']]



combined_df = jb_df.merge(arch_df, on='Asset')
combined_df = combined_df.merge(ljung_last_pvals, on='Asset')
combined_df.to_csv(f"DBEKK_diagnostic__summary_2.csv", index=False)

diagnostic_dbekk.plot_residuals(save_dir=0)
diagnostic_dbekk.plot_correlation_heatmap(time_index=-1)

forecast_dbekk = model_2.forecast(
                models = results_dbekk,
                model_type = 'DBEKK', 
                horizon = total_days
            )
forecasted_covs_dbekk = forecast_dbekk['variance']

#model_2.plot_correlation()
#model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_dbekk)
'''
# Fit Hadamard model 
results_bekk_hadamard = model_2.bekk_model_fit(model_type='Hadamard')
diagnostic_h = diagnostic.Diagnostic(returns=log_returns_df, model=results_bekk_hadamard, names=all_currencies)

ljung_df = diagnostic_h.ljung_box_test()
jb_df = diagnostic_h.jarque_bera_test()
arch_df = diagnostic_h.arch_test()

ljung_last_pvals = ljung_df.iloc[[-1]].T.reset_index()
ljung_last_pvals.columns = ['Asset', 'Ljung-Box p-value (lag max)']

jb_df['Asset'] = ['Asset_' + str(i) for i in jb_df['Asset']]
arch_df['Asset'] = ['Asset_' + str(i) for i in arch_df['Asset']]


combined_df = jb_df.merge(arch_df, on='Asset')
combined_df = combined_df.merge(ljung_last_pvals, on='Asset')
combined_df.to_csv(f"Hadamard_diagnostic__summary_3.csv", index=False)

diagnostic_h.plot_residuals(save_dir='Hadamard', n=3)
diagnostic_h.plot_correlation_heatmap(time_index=-1, save_dir='Hadamard', n=3)

forecast_bekk_hadamard = model_2.forecast(
                models = results_bekk_hadamard,
                model_type = 'Hadamard', 
                horizon = total_days
            )
forecasted_covs_bekk_hadamard = forecast_bekk_hadamard['covariance']
#model_2.plot_correlation()
#model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_bekk_hadamard)

#######

# Fit the OGARCH model with the 'normal' distribution
results_ogarch = model_2.ogarch_model_fit()
diagnostic_ogarch = diagnostic.Diagnostic(returns=log_returns_df, model=results_ogarch, names=all_currencies)

ljung_df = diagnostic_ogarch.ljung_box_test()
jb_df = diagnostic_ogarch.jarque_bera_test()
arch_df = diagnostic_ogarch.arch_test()

ljung_last_pvals = ljung_df.iloc[[-1]].T.reset_index()
ljung_last_pvals.columns = ['Asset', 'Ljung-Box p-value (lag max)']

jb_df['Asset'] = ['Asset_' + str(i) for i in jb_df['Asset']]
arch_df['Asset'] = ['Asset_' + str(i) for i in arch_df['Asset']]

combined_df = jb_df.merge(arch_df, on='Asset')
combined_df = combined_df.merge(ljung_last_pvals, on='Asset')
combined_df.to_csv(f"OGARCH_diagnostic__summary_10.csv", index=False)

diagnostic_ogarch.plot_residuals(save_dir='OGARCH', n=10)
diagnostic_ogarch.plot_correlation_heatmap(time_index=-1, save_dir='OGARCH', n=10)

forecast_ogarch = model_2.forecast(
                models = results_ogarch,
                model_type = 'OGARCH', 
                horizon = total_days
            )
forecasted_covs_ogarch = forecast_ogarch['variance']
#model_2.plot_correlation()
#model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_ogarch_model)

#########

# Fit the CCC model with the 'normal' distribution
results_ccc = model_2.ccc_model_fit()  
diagnostic_ccc = diagnostic.Diagnostic(returns=log_returns_df, model=results_ccc, names=all_currencies)

ljung_df = diagnostic_ccc.ljung_box_test()
jb_df = diagnostic_ccc.jarque_bera_test()
arch_df = diagnostic_ccc.arch_test()

ljung_last_pvals = ljung_df.iloc[[-1]].T.reset_index()
ljung_last_pvals.columns = ['Asset', 'Ljung-Box p-value (lag max)']

jb_df['Asset'] = ['Asset_' + str(i) for i in jb_df['Asset']]
arch_df['Asset'] = ['Asset_' + str(i) for i in arch_df['Asset']]


combined_df = jb_df.merge(arch_df, on='Asset')
combined_df = combined_df.merge(ljung_last_pvals, on='Asset')
combined_df.to_csv(f"CCC_diagnostic__summary_10.csv", index=False)

diagnostic_ccc.plot_residuals(save_dir='CCC', n=10)
diagnostic_ccc.plot_correlation_heatmap(time_index=-1, save_dir='CCC', n=10)

forecast_ccc = model_2.forecast(
                models = results_ccc,
                model_type = 'CCC', 
                horizon = total_days
            )
forecasted_covs_ccc = forecast_ccc['variance']
#model_2.plot_correlation()
#model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_ccc)

#######

# Fit the DCC model with the 'normal' distribution
results_dcc = model_2.dcc_model_fit()
diagnostic_dcc = diagnostic.Diagnostic(returns=log_returns_df, model=results_dcc, names=all_currencies)

ljung_df = diagnostic_dcc.ljung_box_test()
jb_df = diagnostic_dcc.jarque_bera_test()
arch_df = diagnostic_dcc.arch_test()

ljung_last_pvals = ljung_df.iloc[[-1]].T.reset_index()
ljung_last_pvals.columns = ['Asset', 'Ljung-Box p-value (lag max)']

jb_df['Asset'] = ['Asset_' + str(i) for i in jb_df['Asset']]
arch_df['Asset'] = ['Asset_' + str(i) for i in arch_df['Asset']]



combined_df = jb_df.merge(arch_df, on='Asset')
combined_df = combined_df.merge(ljung_last_pvals, on='Asset')
combined_df.to_csv(f"DCC_diagnostic__summary_10.csv", index=False)

diagnostic_dcc.plot_residuals(save_dir='DCC', n=10)
diagnostic_dcc.plot_correlation_heatmap(time_index=-1, save_dir='DCC', n=10)

forecast_dcc = model_2.forecast(
                models = results_dcc,
                model_type = 'DCC', 
                horizon = total_days
            )
forecasted_covs_dcc = forecast_dcc['variance']
#model_2.plot_correlation()
#model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_dcc)
# Calculate realized covariance matrix from the evaluation log returns

returns_eval = eval_log_returns_df.select(['EURUSD=X', 'GBPUSD=X']).to_numpy()
window_size = 5

Sigma_list = []
for i in range(window_size, len(returns_eval)):
    window_data = returns_eval[i-window_size:i]
    Sigma = np.cov(window_data.T)
    Sigma_list.append(Sigma)

# Prepara le matrici previste per ogni modello
H_all_models = [
    forecasted_covs_dvech[window_size:],        # DVECH
    forecasted_covs_svech[window_size:],        # SVECH
    forecasted_covs_bekk[window_size:],         # BEKK
    forecasted_covs_sbekk[window_size:],        # SBEKK
    #forecasted_covs_dbekk[window_size:],        # DBEKK
    forecasted_covs_bekk_hadamard[window_size:],# Hadamard
    forecasted_covs_ogarch[window_size:],       # OGARCH
    forecasted_covs_ccc[window_size:],          # CCC
    forecasted_covs_dcc[window_size:]           # DCC
]

# Calcolo delle perdite
model_names = ['DVECH', 'SVECH', 'SBEKK', 'DBEKK', 'OGARCH', 'CCC', 'DCC']
#model_names = ['SVECH', 'BEKK', 'SBEKK']
#model_names = ['SBEKK', 'DBEKK' 'BEKK']  
#metrics = ['mse', 'mae', 'qlike']
metrics = ['mse', 'mae']
mean_losses, full_losses = model_2.evaluate_losses_all_models(H_all_models, Sigma_list, metrics=metrics)

print("Evaluation Results:", mean_losses)

all_dfs = []

for metric in metrics:
    losses_metric = full_losses[metric]
    # Filter valid columns
    valid_cols = ~np.isnan(losses_metric).any(axis=0) & (losses_metric.std(axis=0) > 1e-8)
    losses_metric_valid = losses_metric[:, valid_cols]
    model_names_valid = [name for i, name in enumerate(model_names) if valid_cols[i]]

    print("Modelli validi per MCS:", model_names_valid)
    print("Shape losses_metric_valid:", losses_metric_valid.shape)

    # MCS
    mcs = ModelConfidenceSet(losses_metric_valid, n_boot=5000, alpha=0.05, show_progress=True)
    mcs.compute()
    results = mcs.results()
    print(results)

    # P-values
    p_values_dict = {model: mcs.pvalues[i] for model, i in zip(model_names, range(len(mcs.pvalues)))}

    # Models included in MCS
    included_models = results.index[results['status'] == 'included'].tolist()
    included_model_names = [model_names_valid[i-1] for i in included_models]
    print("Included models dal MCS:", included_models, included_model_names)
    
    def dummy_mcs_func(loss_matrix_inner):
        name_to_index = {name: i for i, name in enumerate(model_names)}
        return [name_to_index[name] for name in included_models if name in name_to_index]

    df = model_2.build_comparison_df(
        {metric: mean_losses[metric]},
        model_names,
        dummy_mcs_func,
        losses={metric: full_losses[metric]},
        p_values=p_values_dict
    )

    all_dfs.append(df)

# Concatena tutto
comparison_df = pl.concat(all_dfs)
comparison_df.write_csv("comparison_results.csv")

# Plot
for metric in metrics:
    fig = model_2.plot_comparison_for_mcs(comparison_df, metric=metric)
    fig.show()
