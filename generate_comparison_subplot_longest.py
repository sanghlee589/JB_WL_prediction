# -*- coding: utf-8 -*-
"""
One day ahead prediction using MLP(Deep learning)
Use WL data (raw data)
Normalize the input data
v2 : Normalize the output (y) as well and inverse transform

"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPRegressor
import hydroeval as he
from sklearn.model_selection import GridSearchCV
import pickle
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler

# Longest
ids = ['3302645', '3301655', '3301665', '3301623', '3302685', '3302620']

import matplotlib.dates as mdates

fig, axs = plt.subplots(3, 2, figsize=(9, 7), dpi=300, sharex=False)
axs = axs.flatten()

for i, sid in enumerate(ids):
    # Load results again for each centroid
    with open(f'MLP_WT_longest_{sid}.p', 'rb') as infile:
        clf = pickle.load(infile)

    path = r'D:\02_Research\01_DNA_based_floods\Research\data\wl\MLP\03_Longest_WT\Input\\'
    dff = pd.read_excel(path + f'Input_DWT_longest_30days_{sid}.xlsx')
    dff['Date'] = pd.to_datetime(dff['Date'])
    dff.set_index('Date', inplace=True)

    X = dff.copy()
    
    # Load y data
    path = r'D:\02_Research\01_DNA_based_floods\Research\data\wl\MLP\03_Longest_WT\Input\\'
    df = pd.read_csv(path + f'{sid}.csv')
    y = df[sid][30:].copy()
    
   # Split data into train and test sets
    n_train = int(len(df) * 0.8)  # 80% for training
    X_train = X.iloc[:n_train]
    y_train = y[:n_train]
    X_test = X.iloc[n_train:]
    y_test = y[n_train:]
    
    # Normalize input
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Normalize output
    scaler_y = StandardScaler()
    y_train = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
    y_test = scaler_y.transform(y_test.values.reshape(-1, 1)).flatten()

    # Prediction
    y_test_pred = clf.predict(X_test)
    
    # Inverse transform
    y_test_pred_inv = scaler_y.inverse_transform(y_test_pred.reshape(-1, 1)).flatten()
    y_test_inv = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

    # Extract dates
    test_dates = X.index[n_train:]
    mask = (test_dates >= pd.to_datetime("2024-01-07")) & (test_dates <= pd.to_datetime("2024-12-31"))
    
    # Subset for 2024 only
    t_plot = test_dates[mask]
    y_true_plot = y_test_inv[mask]
    y_pred_plot = y_test_pred_inv[mask]

    # NSE and RMSE
    nse = he.evaluator(he.nse, y_pred_plot, y_true_plot)[0]
    rmse = np.sqrt(np.mean((y_true_plot - y_pred_plot) ** 2))

    # Plot
    ax = axs[i]
    ax.plot(t_plot, y_true_plot, '--', color='b', label='Actual')
    ax.plot(t_plot, y_pred_plot, color='r', label='Predicted')
    ax.set_title(f'Longest: {sid}', fontsize=10)
    ax.text(0.95, 0.90, f'NSE={nse:.2f}', transform=ax.transAxes, ha='right', fontsize=10)
    ax.text(0.95, 0.82, f'RMSE={rmse:.2f}', transform=ax.transAxes, ha='right', fontsize=10)
    ax.set_ylabel('Water Level [m]')
    
    if i in [4, 5]:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))  # every 3 months
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%Y'))  # keep format as YYYY-MM
        ax.tick_params(axis='x', rotation=0)
    else:
        ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)

    if i == 0:
        ax.legend(loc='upper left', fontsize=10)
plt.tight_layout()
plt.subplots_adjust(bottom=0.1)
plt.savefig('MLP_WT_longest_based_subplot.jpeg', dpi=300)
plt.show()
