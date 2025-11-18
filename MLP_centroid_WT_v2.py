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

# DataFrame to store hyperparameters for each cluster
hyperparams_df = pd.DataFrame(columns=['Cluster_ID',"activation", "alpha", "hidden_layer_sizes", "learning_rate", "solver"])

# DataFrame to store performance metrics for each cluster
metrics_df = pd.DataFrame(columns=[
    "Cluster_ID", "Train_Corrcoef", "Train_NSE", "Train_MSE", "Train_RMSE",
    "Test_Corrcoef", "Test_NSE", "Test_MSE", "Test_RMSE"])

for sid in ids :
   
    # Data preprocessing    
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
    
    # =============================================================================
    # Tuning the hyperparameters
    # =============================================================================
    mlp = MLPRegressor(max_iter=3000)
    
    parameter_space = {
        'hidden_layer_sizes': [(1,), (2,), (3,), (4,), (5,),(6,), (7,), (8,),
                                (9,), (10,), (11,),(12,), (13,), (14,), (15,),
                                (16,), (17,), (18,),(19,), (20,)],
        'activation': ['logistic','tanh' ,'relu'],
        'solver':  ['sgd','adam'],
        'alpha': [0.01, 0.02, 0.03],
        'learning_rate':  ['constant'],
        'random_state' : [1]
    }    
    
    
    clf = GridSearchCV(mlp, parameter_space, n_jobs=-1, cv=2)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    
    print('Best parameters found:\n', clf.best_params_)
 
    # Save the best hyperparameters to the DataFrame
    hyperparams_df = pd.concat([hyperparams_df, pd.DataFrame({
        "Cluster_ID": sid,
        "activation": clf.best_params_['activation'],
        "alpha": clf.best_params_['alpha'],
        "hidden_layer_sizes": clf.best_params_['hidden_layer_sizes'],
        "learning_rate": clf.best_params_['learning_rate'],
        "solver":  clf.best_params_['solver']
    })], ignore_index=True)
    
    # saving the MLP model 
    with open(f'MLP_WT_longest_{sid}.p', 'wb') as outfile:
        pickle.dump(clf, outfile)
    
    # # load saved k-means clustering
    # with open(f'MLP_{cluster_ID}.p', 'rb') as infile:
    #     clf = pickle.load(infile)

    # apply MLP model for training and testing data    
    y_train_predicted = clf.predict(X_train)
    y_test_predicted = clf.predict(X_test)

    # calculate MSE
    train_mse = mean_squared_error(y_train, y_train_predicted)
    test_mse = mean_squared_error(y_test, y_test_predicted)


    # 예측 결과 복원
    y_train_predicted = scaler_y.inverse_transform(y_train_predicted.reshape(-1, 1)).flatten()
    y_test_predicted = scaler_y.inverse_transform(y_test_predicted.reshape(-1, 1)).flatten()
    
    # 원래 데이터도 복원
    y_train = scaler_y.inverse_transform(y_train.reshape(-1, 1)).flatten()
    y_test = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

    
    # calculate NSE
    nse_training = he.evaluator(he.nse, y_train_predicted, y_train)
    nse_testing = he.evaluator(he.nse, y_test_predicted, y_test)
    
    # calculate RMSE
    RMSE_training = np.sqrt(np.sum((y_train - y_train_predicted)**2)/len(y_train))
    RMSE_testing = np.sqrt(np.sum((y_test - y_test_predicted)**2)/len(y_test))
    
    # Calculate correlation coefficient
    corrcoef_train = np.corrcoef(y_train_predicted, y_train)[0, 1]
    corrcoef_test = np.corrcoef(y_test_predicted, y_test)[0, 1]


    # Save the performance metrics to the DataFrame
    metrics_df = pd.concat([metrics_df, pd.DataFrame({
        "Cluster_ID": [sid],
        "Train_Corrcoef": [corrcoef_train],
        "Train_NSE": [nse_training[0]],
        "Train_MSE": [train_mse],
        "Train_RMSE": [RMSE_training],
        "Test_Corrcoef": [corrcoef_test],
        "Test_NSE": [nse_testing[0]],
        "Test_MSE": [test_mse],
        "Test_RMSE": [RMSE_testing]
    })], ignore_index=True)
    
    # =============================================================================
    # Plot
    # =============================================================================
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), dpi=300)

    t = dff.index
    
    ax1.plot(t[:n_train], y_train, '--',label='Actual',color='b')
    ax1.plot(t[:n_train], y_train_predicted, label='Predicted',color='r')
    # ax1.set_xlabel('Year')
    ax1.set_ylabel('Water Level [m]')
    ax1.set_title(f'MLP-WT-longest - Training (Centriod ID={sid})')
    ax1.text(0.9, 0.93, 'NSE='+str(np.round(nse_training[0],2)),\
              horizontalalignment='center', verticalalignment='center', transform=ax1.transAxes)
    ax1.text(0.9, 0.85, 'RMSE='+str(np.round(RMSE_training,2)),\
              horizontalalignment='center', verticalalignment='center', transform=ax1.transAxes)    

        
    ax2.plot(t[n_train:], y_test, '--',label='Actual',color='b')
    ax2.plot(t[n_train:], y_test_predicted, label='Predicted',color='r')
    # ax2.set_xlabel('Year')
    ax2.set_ylabel('Water Level [m]')
    ax2.set_title(f'MLP-WT-longest - Testing (Centriod ID={sid})')
    ax2.legend(loc='upper left')
    ax2.text(0.9, 0.93, 'NSE='+str(np.round(nse_testing[0],2)),\
              horizontalalignment='center', verticalalignment='center', transform=ax2.transAxes)
    ax2.text(0.9, 0.85, 'RMSE='+str(np.round(RMSE_testing,2)),\
              horizontalalignment='center', verticalalignment='center', transform=ax2.transAxes)    
    
    
    plt.tight_layout()
    plt.savefig(f'MLP_WT_longest_result_ID={sid}')
    plt.show()
    
    print(f'Cluster ID ={sid}')
    print(nse_training[0], RMSE_training, nse_testing[0], RMSE_testing, \
          clf.best_params_['activation'], clf.best_params_['alpha'], 
          clf.best_params_['hidden_layer_sizes'], clf.best_params_['learning_rate'], 
          clf.best_params_['random_state'], clf.best_params_['solver'])
    print()

# Save all hyperparameters to a CSV file
hyperparams_df.to_csv('MLP_1m_best_hyperparameters_MI_DWT_longest.csv', index=False)

# Save all performance metrics to a separate CSV file
metrics_df.to_csv('MLP_1m_performance_metrics_MI_DWT_longest.csv', index=False)
