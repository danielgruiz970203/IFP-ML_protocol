import sys,os, contextlib
from tqdm import tqdm as original_tqdm
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.feature_selection import SelectKBest, mutual_info_regression, f_regression
from calc_metrics import calc_metrics
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler
from sklearn.model_selection import cross_validate,cross_val_score,StratifiedKFold, StratifiedGroupKFold, KFold,RepeatedStratifiedKFold
from feature_selector import BorutaSelector,RFECVSelector,KBestSelector
from split_preprocessing import pre_treatment
from split_postprocessing import spxy_kennardstone, correlation_filter,variance_filter
from Stability import StabilitySelector
from sklearn.base import clone
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.svm import SVR, LinearSVR
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor 
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression



RANDOM_STATE = 42

REGRESSORS_CORE = [
    ("Ridge", Ridge()),
    ("ElasticNet", ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=50000,random_state=RANDOM_STATE)), 
    ("LinearSVR", LinearSVR(random_state=RANDOM_STATE, max_iter=20000)),
    ("SVR_RBF", SVR(kernel="rbf")),
    ("RandomForest", RandomForestRegressor(n_estimators=500,
                                            max_depth=4, #–6
                                            min_samples_leaf=3,  #–5
                                            min_samples_split=6, #–10
                                            max_features="sqrt", #ou 0.5,
                                            random_state=RANDOM_STATE, n_jobs=1)),
    ("ExtraTrees", ExtraTreesRegressor(n_estimators=500,
                                            max_depth=4, #–6
                                            min_samples_leaf=3,  #–5
                                            min_samples_split=6, #–10
                                            max_features="sqrt", #ou 0.5,
                                            random_state=RANDOM_STATE, n_jobs=1)),
    ("GradientBoosting", GradientBoostingRegressor(random_state=RANDOM_STATE)),
    ("HistGradientBoosting", HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
    ("KNeighbors", KNeighborsRegressor(n_neighbors=5)),
    ("GaussianProcess", GaussianProcessRegressor(kernel = (ConstantKernel(1.0, constant_value_bounds=(1e-3, 1e3)) 
                                                        * Matern(length_scale=1.0, length_scale_bounds=(1e-80, 1e3), nu=1.5) 
                                                        + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e0))),
                                                        normalize_y=True,n_restarts_optimizer=3, random_state=RANDOM_STATE))
    ]

FEATURE_SELECTORS ={'KBest-MutualInformation':KBestSelector(score_func='mutual_info')
    ,'KBest-f_regression':KBestSelector(score_func='f_regression')
    ,'Boruta-RF':BorutaSelector(estimator=RandomForestRegressor(n_estimators=400, random_state=RANDOM_STATE, n_jobs=1))
    ,'Boruta-GBR':BorutaSelector(estimator=GradientBoostingRegressor(n_estimators=400, random_state=RANDOM_STATE))
    ,'RFE-ElasticNet':RFECVSelector(estimator=ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=50000,random_state=RANDOM_STATE))
    #,'RFE-RF':RFECVSelector(estimator=RandomForestRegressor(n_estimators=400, random_state=RANDOM_STATE, n_jobs=1))    
        }

def select_data(df, Xcols, ycol):
    
    X = df[Xcols]
    y = df[ycol]
    return X,y 

def make_pipeline( fselector=BorutaSelector(estimator=RandomForestRegressor(n_estimators=400, random_state=RANDOM_STATE, n_jobs=-1),
        max_iter=100,  min_features_to_select=4 ), data_type=' ',count_columns=[],binary_columns=[]):

    feature_stability = fselector#StabilitySelector(fselector,n_repeats=20,
                        #                                n_splits=5,
                        #                                threshold=0.80,
                        #                                max_features=25,
                        #                                random_state=RANDOM_STATE)
    if "bin" in data_type:
        return [("feature_stability", feature_stability)]
    
    elif ("cnt" in data_type) and ("pubchem" in data_type):
        count_pipeline = Pipeline([("log1p",FunctionTransformer(np.log1p,validate=False)),
                            ("maxabsscaler",MaxAbsScaler())])
        preprocessor = ColumnTransformer([("count",count_pipeline,count_columns), 
                                  ("binary","passthrough", binary_columns)])
        return [("preprocessor", preprocessor), ("feature_stability", feature_stability)]                                                                     
                                                                                                                                            
    elif "cnt" in data_type :
        return [('log1p',FunctionTransformer(np.log1p, validate=False)),
                    ("maxabsscaler",MaxAbsScaler()),("feature_stability", feature_stability)]
    else:   
        return [("feature_stability", feature_stability)]


def run_models_on_cv(preproc,fselector,data, data_type,n_splits=5, n_bins=3,regressors=None,random_state=RANDOM_STATE):
    """Lazy Predict em CV ( sem data leakge) para analisar familias de modelos"""

    X_tr, X_te, y_tr, y_te = data
    Xtr = X_tr.to_numpy() if isinstance(X_tr, pd.DataFrame) else np.asarray(X_tr)
    ytr = pd.Series(np.asarray(y_tr).ravel()).reset_index(drop=True)

    try:
        q = min(n_bins, max(2,ytr.nunique()))
        ybin = pd.qcut(ytr, q=q,labels=False,duplicates='drop')
        cv_ = StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=RANDOM_STATE)
    except Exception:
        cv_ = KFold(n_splits=n_splits,shuffle=True,random_state=RANDOM_STATE)

    if regressors is None:
         regressors_list = [(name, cls) for (name, cls) in REGRESSORS_CORE]
    else:
         regressors_list = regressors
    if not regressors_list:
         raise RuntimeError("Nenhum regressor disponível.")

    Xte = X_te if isinstance(X_te, pd.DataFrame) else pd.DataFrame(X_te, columns=[f"x{i}" for i in range(X_te.shape[1])]).to_numpy()
    yte = pd.Series(np.asarray(y_te).ravel()).reset_index(drop=True).to_numpy()

    print("    outside folds feature selection runing...")
    select_features = fselector.fit(X_tr,y_tr).selected_features_
    selected_features_list = list(select_features)
    out_fselected = X_tr.iloc[:,selected_features_list].columns
    
    Xtr_opt = X_tr.iloc[:,selected_features_list].to_numpy()
    Xte_opt = X_te.iloc[:,selected_features_list].to_numpy()
    
    if  ("cnt" in data_type) and ("pubchem" in data_type):
        cnt_pipeline = Pipeline([("log1p",FunctionTransformer(np.log1p,validate=False)),
                                                        ("maxabsscaler",MaxAbsScaler())])
        cnt_cols = [idx for idx,col in enumerate(out_fselected)  if ("IFP" in col)]
        bin_cols = [idx for idx,col in enumerate(out_fselected) if col.startswith("Pub")]

        preprocessor_ = ColumnTransformer([("count",cnt_pipeline,cnt_cols),
                                                ("binary","passthrough", bin_cols)])
        preproc_=[("preprocessor", preprocessor_), preproc[-1]]
    elif ("cnt" in data_type):
        preproc_ = [('log1p',FunctionTransformer(np.log1p, validate=False)),
                    ("maxabsscaler",MaxAbsScaler()), preproc[-1]]

    models=[]
    for name, Regressor in regressors_list:

        if  ("_cnt_" in data_type):
            pre_reg_o = preproc_ +[("model", clone(Regressor))]
        else:
            pre_reg_o = preproc +[("model", clone(Regressor))]
        del pre_reg_o[-2]
        pre_reg_opt = Pipeline(pre_reg_o)


        pre_reg = Pipeline(preproc +[("model", clone(Regressor))])

        metrics = calc_metrics(name,pre_reg, Xtr,Xte,ytr,yte,
                                    cv_,X_tr, y_tr, ybin,n_splits,
                                        pre_reg_opt,Xtr_opt,Xte_opt,out_fselected)                                                    

        models.append(metrics)
        
    return models
 
def split_test(X,y,ifp_type, file_name, df_name,regressors = [("LinearRegression", LinearRegression())] ,test_size_list=[0.3,0.25,0.2,0.15]):
    final = []
    for test_size in test_size_list:
        X_train, X_test, y_train, y_test = spxy_kennardstone(X,y,test_size, metric=ifp_type)

        # ------------------------------------------------------------------
        # ----------------Variance & correlation filtering------------------
        X_tr_filtered = correlation_filter (variance_filter(X_train,cutoff=0.05),cutoff=0.85)
        X_te_filtered = X_test.copy()[X_tr_filtered.columns]
        # ------------------------------------------------------------------
        # -------------Feature selector and algorithm mapping---------------
        count_columns = [col for col in X_tr_filtered.columns if ("IFP" in col)] if ("cnt" in df_name) else []
        binary_columns = X_tr_filtered.columns if ("cnt" not in df_name) else [col for col in X_tr_filtered.columns if col.startswith("Pub")]
        data = X_tr_filtered, X_te_filtered, y_train, y_test

        selecname, selec = list(FEATURE_SELECTORS.keys())[0], list(FEATURE_SELECTORS.values())[0]
        pp_preproc = make_pipeline( fselector=selec, data_type= df_name,
                                count_columns=count_columns,binary_columns=binary_columns)
        pp_summary = run_models_on_cv(pp_preproc,selec,data,data_type=df_name, n_splits=5,n_bins=3,regressors=regressors)
        
        pp_summary = {**{"test_size": test_size}, **pp_summary[0]}
        
        final.append(pp_summary)
    pp_summary_final = pd.DataFrame(final)
    pp_summary_final['Feature_selector'] = [f'{selecname}']*len(pp_summary_final)
    pp_summary_final['method'] = [f'{selecname}']*len(pp_summary_final)
    print(pp_summary_final)
    pp_summary_final.to_csv(os.path.join(f"./results/{file_name}_{selecname}_pp_summary_cv_best_split_test_size.csv"),sep= "\t")

    return
              
def main(ref_file,ifp_file,save_path,fp_types="ifp"):
     
    Xcols, ycol,df_full,file_name,df_name, ifp_type = pre_treatment(ref_file,ifp_file,save_path,fp_types)

    X, y = select_data(df_full, list(Xcols.columns), list(ycol.to_frame().columns))
    
    #best_split_test = split_test(X,y,ifp_type, file_name, df_name)
    best_split_test = 0.2
    X_train, X_test, y_train, y_test = spxy_kennardstone(X,y,best_split_test, metric=ifp_type)
    
    # ------------------------------------------------------------------
    # ----------------Variance & correlation filtering------------------
    X_tr_filtered = correlation_filter (variance_filter(X_train,cutoff=0.025),cutoff=0.85)
    X_te_filtered = X_test.copy()[X_tr_filtered.columns]
    # ------------------------------------------------------------------
    # -------------Feature selector and algorithm mapping---------------
    count_columns = [col for col in X_tr_filtered.columns if ("IFP" in col)] if ("cnt" in df_name) else []
    binary_columns = X_tr_filtered.columns if ("cnt" not in df_name) else [col for col in X_tr_filtered.columns if col.startswith("Pub")]
    print(" ")
    print(f"Database: {file_name}, option: {fp_type}")
    print(f'number of features in database: {len(X.columns)}')
    print(f'number of features for feature selection: {len(X_tr_filtered.columns)}')
    print(f"Train set size ({(1-best_split_test)*100:.0f} %): {len(X_tr_filtered)} & Test set size ({(best_split_test)*100:.0f} %): {len(X_te_filtered)}")
    data = X_tr_filtered, X_te_filtered, y_train, y_test
    
    os.makedirs("./results",exist_ok=True)            
    for selecname,fselector in zip(FEATURE_SELECTORS.keys(),FEATURE_SELECTORS.values()):
        print(" ")
        print(f"selector : {selecname}")
        pp_preproc = make_pipeline( fselector=fselector, data_type= df_name,
                                       count_columns=count_columns,binary_columns=binary_columns)
        
        pp_summary =pd.DataFrame (run_models_on_cv(pp_preproc,fselector,data,data_type= df_name, n_splits=5,n_bins=3))
        pp_summary['Feature_selector'] = [f'{selecname}']*len(pp_summary)
        pp_summary['method'] = [f'{selecname}']*len(pp_summary)
        
    # ------------------------------------------------------------------
        pp_summary.to_csv(os.path.join(f"{save_path}/{df_name}_{selecname}_pp_summary_cv.csv"),sep= "\t")
    # ------------------------------------------------------------------

if __name__ == "__main__":
    ref_file = sys.argv[1]
    ifp_file=sys.argv[2]
    save_path = sys.argv[3]
    fp_type = sys.argv[4]
    
    main(ref_file, ifp_file,save_path,fp_types=fp_type)


 
