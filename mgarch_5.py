import sure_functions
import class_mgarch

# Get currency names
all_currencies = symbols = ['EURUSD=X', 'GBPUSD=X', 'USDJPY=X', 'AUDUSD=X', 'NZDUSD=X']

# Get the log returns of all currency pairs
log_returns_df = sure_functions.get_currency_pairs(all_currencies)
#log_returns_df = log_returns_df[:, :6]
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
forecast_dvech = model_2.forecast(horizon=5)
model_2.plot_correlation()
model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_dvech)
print(results_dvech['alpha'])
print(results_dvech['beta'])

# Fit the SVECH model with the 'normal' distribution
results_svech = model_2.vech_model_fit(model_type='SVECH')
#forecast_svech = model_2.forecast(horizon=5)
model_2.plot_correlation()
model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_svech)
print(results_svech['alpha'])
print(results_svech['beta'])

###########

# Fit the BEKK model
results_bekk = model_2.bekk_model_fit()
#forecast_bekk = model_2.forecast(horizon=5)
model_2.plot_correlation()
model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_bekk)
print(results_bekk['A'])
print(results_bekk['B'])

# Fit the SBEKK model
results_sbekk = model_2.bekk_model_fit(model_type='SBEKK')
#forecast_sbekk = model_2.forecast(horizon=5)
model_2.plot_correlation()
model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_sbekk)
print(results_sbekk['A'])
print(results_sbekk['B'])

# Fit Hadamard model 
results_bekk_hadamard = model_2.bekk_model_fit(model_type='Hadamard')
#forecast_bekk_hadamard = model_2.forecast(horizon=5)
model_2.plot_correlation()
model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_bekk_hadamard)
print(results_bekk_hadamard['A'])
print(results_bekk_hadamard['B'])

# Fit DBEKK model 
results_dbekk = model_2.bekk_model_fit(model_type='DBEKK')
#forecast_dbekk = model_2.forecast(horizon=5)
model_2.plot_correlation()
model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_dbekk)
print(results_dbekk['A'])
print(results_dbekk['B'])

#######

# Fit the OGARCH model with the 'normal' distribution
results_ogarch = model_2.ogarch_model_fit()
#forecast_ogarch_model = model_2.forecast(horizon=5)
#model_2.plot_correlation()
#model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_ogarch_model)
print(results_ogarch['Loadings'])

#########

# Fit the CCC model with the 'normal' distribution
results_ccc = model_2.ccc_model_fit()
#forecast_ccc = model_2.forecast(horizon=5)
model_2.plot_correlation()
model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_ccc)

#######

# Fit the DCC model with the 'normal' distribution
results_dcc = model_2.dcc_model_fit()
#forecast_dcc = model_2.forecast(horizon=5)
model_2.plot_correlation()
model_2.plot_correlation_comparison()
#model_2.plot_forecast(forecast_dcc)
print(results_dcc['alpha'])
print(results_dcc['beta'])


# 1. Report interattivo (HTML)
model_2.generate_report('interactive')

# 2. Dashboard web
model_2.generate_report('dashboard')

# 3. Report PDF (richiede wkhtmltopdf)
model_2.generate_report('pdf')