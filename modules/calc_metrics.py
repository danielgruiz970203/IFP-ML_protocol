import numpy as np
import pandas as pd
from datetime import datetime
import time
from scipy.stats import spearmanr
from sklearn.model_selection import cross_validate,cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error,mean_squared_error, make_scorer

def spearman_score (ytrue,ypred):
    spearman_r, spearman_p = spearmanr(ytrue,ypred)
    return spearman_r

def calc_metrics(name,pre_reg, Xtr,Xte,ytr,yte,
                        cv_,X_tr, y_tr, ybin,n_splits,
                            pre_reg_opt,Xtr_opt,Xte_opt,out_fselected):
    
    print(datetime.now().strftime("%H:%M:%S"))
    t0 = time.perf_counter()

    print(f"    runnig {name} outter cross-validation ... ") 
    cv_opt = cross_val_score(pre_reg_opt,Xtr_opt,ytr,cv=cv_.split(Xtr_opt, ybin),scoring='r2')  
    print(datetime.now().strftime("%H:%M:%S"))
    print(f"    runnig {name} inner cross-validation ... ")
    print("    inside folds feature selection runing...")
    try:
        scores = cross_validate(pre_reg,X_tr, ytr,cv=cv_.split(X_tr, ybin),scoring={"r2": "r2",
                                                                                        "rmse": "neg_root_mean_squared_error",
                                                                                        "mae": "neg_mean_absolute_error",
                                                                                        "spearmanr": make_scorer(spearman_score, greater_is_better=True) 
                                                                                    }, return_estimator=True,return_train_score=True,n_jobs=-1)
    except :
        scores = cross_validate(pre_reg,X_tr, ytr,cv=cv_.split(X_tr, y_tr),scoring={"r2": "r2",
                                                                                      "rmse": "neg_root_mean_squared_error",
                                                                                      "mae": "neg_mean_absolute_error",
                                                                                      "spearmanr": make_scorer(spearman_score, greater_is_better=True)
                                                                                     }, return_estimator=True,return_train_score=True,n_jobs=-1)

    
    print(datetime.now().strftime("%H:%M:%S"))
    print(f"    runnig {name} fitting optimistic & robust models ... ")   
    pre_reg_opt.fit(Xtr_opt,ytr)
    pre_reg.fit(X_tr,ytr)   
    ytrpred_opt= pre_reg_opt.predict(Xtr_opt)
    ytrpred= pre_reg.predict(X_tr)
    ypred_opt= pre_reg_opt.predict(Xte_opt)
    ypred = pre_reg.predict(Xte)
    print(" ")    
    print(f"Optimistic model construction F selection & cv outside folds:")
    print(f"    Model r-squared: {r2_score(ytr,ytrpred_opt):.4f}") 
    print(f"    Model RMSE:{mean_squared_error(ytr,ytrpred_opt)**(0.5):.4f}")  
    print(f"    Model MAE:{mean_absolute_error(ytr,ytrpred_opt):.4f}")   
    print(f"    Model spearmanr:{spearman_score(ytr,ytrpred_opt):.4f}")  
    print(f"    External validation: {r2_score(yte,ypred_opt):.4f}")
    print(f"    Test RMSE:{mean_squared_error(yte,ypred_opt)**(0.5):.4f}")  
    print(f"    Test MAE:{mean_absolute_error(yte,ypred_opt):.4f}") 
    print(f"    Test spearmanr:{spearman_score(yte,ypred_opt):.4f}") 

    print(f"    ***Outter cross-validation metrics***")
    print(f"    Cross-validation 5-Fold:{cv_opt} \n   --> {np.mean(cv_opt):.4f} +/- {np.std(cv_opt):.4f}")
    print(f"    Outter Folds Selected Features: {len(out_fselected)} features, features: {out_fselected}")
    print(" ")
    print(f"Robust model construction F selection & cv in folds:")    
    print(f"    Model r-squared: {r2_score(ytr,ytrpred):.4f}")    
    print(f"    External validation: {r2_score(yte,ypred):.4f}")
    print(f"    Test spearmanr:{spearman_score(yte,ypred):.4f}")
    print(f"    ***Inner cross-validation metrics***")
    print(f"    Test r-squared:{scores['test_r2']} \n   --> {np.mean(scores['test_r2']):.4f} +/- {np.std(scores['test_r2']):.4f}")
    print(f"    Test RMSE:{scores['test_rmse']} \n  --> {np.mean(-scores['test_rmse']):.4f} +/- {np.std(-scores['test_rmse']):.4f}")
    print(f"    Test MAE:{scores['test_mae']} \n    --> {np.mean(-scores['test_mae']):.4f} +/- {np.std(-scores['test_mae']):.4f}")
    print(f"    Test spearmanr:{scores['test_spearmanr']} \n  --> {np.mean(scores['test_spearmanr']):.4f} +/- {np.std(scores['test_spearmanr']):.4f}")
    print(f"    Train r-squared:{scores['train_r2']} \n --> {np.mean(scores['train_r2']):.4f} +/- {np.std(scores['train_r2']):.4f}")
    print(f"    Train RMSE:{scores['train_rmse']} \n    --> {np.mean(-scores['train_rmse']):.4f} +/- {np.std(-scores['train_rmse']):.4f}")
    print(f"    Train MAE:{scores['train_mae']} \n  --> {np.mean(-scores['train_mae']):.4f} +/- {np.std(-scores['train_mae']):.4f}")
    print(f"    Train spearmanr:{scores['train_spearmanr']} \n  --> {np.mean(scores['train_spearmanr']):.4f} +/- {np.std(scores['train_spearmanr']):.4f}")
    nfeat_ = 0
    feat_list=[]
    for i, est in enumerate(scores["estimator"]):
        selec = est.named_steps["feature_stability"]   # ajuste o nome do step
        nfeat = selec.get_support().sum()
        nfeat_+= nfeat
        feat = [col for col in X_tr.columns*selec.get_support() if col != '']
        feat_list += feat 
        #print(f"    Fold {i+1}: {nfeat} features, features: {feat}")
    elapsed = time.perf_counter() - t0
    print(datetime.now().strftime("%H:%M:%S"))
    print(f"Elapsed: {elapsed:.2f} s")
    print(" ")
    feature_stab = np.unique(np.array(feat_list),return_counts=True)
    feature_stab_dict = {f'incvfeature(%)|{feat}': 100*(feature_stab[1][idx]/n_splits) for idx,feat in enumerate(feature_stab[0])}
    feature_out_dict = {f'outcvfeature(%)|{feat}': 100 for feat in out_fselected}
    print(f"    Stability feature inner cv folds: mean {nfeat_/n_splits} features, features: {feature_stab_dict}")

    return {**{f"Regressor": name, 'Q^2cv':f"{np.mean(scores['test_r2']):.4f}", 'sdQ^2cv':f"{np.std(scores['test_r2']):.4f}",
                    'RMSEcv':f"{np.mean(scores['test_rmse']):.4f}", 'sdRMSEcv':f"{np.std(scores['test_rmse']):.4f}",
                    'MAEcv':f"{np.mean(scores['test_mae']):.4f}", 'sdMAEcv':f"{np.std(scores['test_mae']):.4f}",                       
                    'Spearmanrcv':f"{np.mean(scores['test_spearmanr']):.4f}", 'sdSpearmanrcv':f"{np.std(scores['test_spearmanr']):.4f}",                       
                    'r^2_tr': f'{r2_score(ytr,ytrpred):.4f}', 'Ext_te': f'{r2_score(yte,ypred):.4f}',
                    'RMSEtr':f"{mean_squared_error(ytr,ytrpred)**(0.5):.4f}", 'MAEtr':f"{mean_absolute_error(ytr,ytrpred):.4f}", 
                    'Spearmanrtr':f"{spearman_score(ytr,ytrpred):.4f}",
                    'RMSEte':f"{mean_squared_error(yte,ypred)**(0.5):.4f}",'MAEte':f"{mean_absolute_error(yte,ypred):.4f}",   
                    'Spearmanrte':f"{spearman_score(yte,ypred):.4f}",
                    'nfeaturescv':f"{nfeat_/n_splits:.4f}"
                },
                **feature_stab_dict,
                **{'Q^2_Opt':f'{np.mean(cv_opt):.4f}', 'sdQ^2Opt':f'{np.std(cv_opt):.4f}',
                    'r^2_trOpt': f'{r2_score(ytr,ytrpred_opt):.4f}', 'Ext_teOpt': f'{r2_score(yte,ypred_opt):.4f}',
                    'RMSEtrOpt':f"{mean_squared_error(ytr,ytrpred_opt)**(0.5):.4f}", 'MAEtrOpt':f"{mean_absolute_error(ytr,ytrpred_opt):.4f}", 
                    'SpearmanrtrOpt':f"{spearman_score(ytr,ytrpred_opt):.4f}",
                    'RMSEteOpt':f"{mean_squared_error(yte,ypred_opt)**(0.5):.4f}",'MAEteOpt':f"{mean_absolute_error(yte,ypred_opt):.4f}",
                    'SpearmanrteOpt':f"{spearman_score(yte,ypred_opt):.4f}",
                    'nfeaturesOpt':f"{len(out_fselected):.4f}"
                },
                **feature_out_dict                   
            }                       


"""
if __name__ == '__main__':

    name,Regressor = 
    pre_reg, Xtr,Xte,ytr,yte =
    cv_,X_tr, y_tr, ybin,n_splits =
    pre_reg_opt,Xtr_opt,Xte_opt,out_fselected =


    calc_metrics(name,Regressor, 
                    pre_reg, Xtr,Xte,ytr,yte,
                        cv_,X_tr, y_tr, ybin,n_splits,
                            pre_reg_opt,Xtr_opt,Xte_opt,out_fselected)
"""