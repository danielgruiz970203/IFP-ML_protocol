import pandas as pd
import numpy as np
from Kennardstone import kennardstone
from sklearn.preprocessing import StandardScaler, KBinsDiscretizer,FunctionTransformer, MaxAbsScaler

def spxy_kennardstone(X,y,test_size=0.2,metric="jaccard"):  # jaccard para binarios 
    """
    Divide os dados por faixas de y e aplica Kennard–Stone em cada faixa.
    Retorna:
    -------
    X_train, X_test, y_train, y_test
    """
    y_binned = KBinsDiscretizer(n_bins = 3, encode='ordinal', 
                     strategy='quantile').fit_transform(y)
    
    train_list, test_list =[], []   
    for  bin in np.unique(y_binned):
        idx_bin = np.where (y_binned==bin)[0]                
        X_bin = X.iloc[idx_bin,:]        
        train_idx, test_idx = kennardstone(X_bin, test_size = test_size, metric= metric)
                
        train_list.extend(idx_bin[k] for k in train_idx)
        test_list.extend(idx_bin[k] for k in test_idx)


    X_train, X_test, y_train, y_test = (X.iloc[train_list,:].copy() , X.iloc[test_list,:].copy() ,
                                         y.iloc[train_list,:].copy() , y.iloc[test_list,:].copy())
    return X_train, X_test, y_train, y_test

def variance_filter (X,cutoff= 0.02):
    var_threshold  = cutoff
    variances = X.var(ddof=0)
    low_var_cols = X.columns[variances< var_threshold].tolist()
    if low_var_cols:
        X_ = X.copy()
        X_.drop(columns=low_var_cols,inplace=True)
        ordered_cols = (variances.drop(index=low_var_cols)
                              .sort_values(ascending=False,kind="stable")
                              .index)
        return X_.loc[:,ordered_cols].copy()
    else:
        ordered_cols = (variances.sort_values(ascending=False,kind="stable")
                      .index)
        return X.loc[:,ordered_cols].copy()
    
        
def correlation_filter (X, cutoff=0.85):
     
    """
    Remove colunas correlacionadas, preservando as primeiras colunas de X.
    Pressupõe que X já está ordenado da maior para a menor variância.
    """
    correlation_matrix = X.corr()
    colunas = X.columns
    rmcorr_col = set()


    for pos, col in enumerate(colunas):
        if col in rmcorr_col:continue


        later_cols = colunas[pos+1:]
        filtered = correlation_matrix.loc[col,later_cols]
        corr_cols = filtered[filtered > cutoff].index
        rmcorr_col.update(corr_cols)
    X_ = X.copy()    
    return   X_.drop(columns=rmcorr_col)