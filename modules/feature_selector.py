import pandas as pd
import numpy as np
from boruta import BorutaPy
from sklearn.base import BaseEstimator, TransformerMixin,clone
from sklearn.feature_selection import SelectKBest, mutual_info_regression, f_regression, RFECV
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, KFold, RepeatedKFold, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


RANDOM_STATE = 42


class BorutaSelector(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        estimator=None,
        max_iter=100,
        min_features_to_select=4,
        random_state=42
    ):
        self.estimator = estimator
        self.max_iter = max_iter
        self.min_features_to_select = min_features_to_select
        self.random_state = random_state

    def fit(self, X, y):
        X_array = np.asarray(X)
        y_array = np.asarray(y).ravel()

        if self.estimator is not None:
            base_estimator = clone(self.estimator)
        else:
            base_estimator = RandomForestRegressor(
                n_estimators=400,
                random_state=self.random_state,
                n_jobs=-1
            )

        self.boruta_ = BorutaPy(
            estimator=base_estimator,
            n_estimators="auto",
            max_iter=self.max_iter,
            random_state=self.random_state,
            verbose=0
        )

        self.boruta_.fit(X_array, y_array)

        support = self.boruta_.support_.copy()

        if support.sum() < self.min_features_to_select:
            ranking = self.boruta_.ranking_
            top_idx = np.argsort(ranking)[:self.min_features_to_select]
            support[top_idx] = True

        self.support_ = support
        self.selected_features_ = np.where(self.support_)[0]
        self.n_selected_features_ = len(self.selected_features_)
        self.ranking_ = self.boruta_.ranking_.copy()

        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns)
            self.selected_feature_names_ = self.feature_names_in_[self.support_]
        else:
            self.feature_names_in_ = None
            self.selected_feature_names_ = self.selected_features_

        return self

    def transform(self, X):
        check_is_fitted(self, ["support_", "selected_features_"])
        X_array = np.asarray(X)
        return X_array[:, self.selected_features_]

    def get_support(self, indices=False):
        check_is_fitted(self, ["support_"])

        if indices:
            return self.selected_features_

        return self.support_

    def get_feature_summary(self):
        check_is_fitted(
            self,
            [
                "support_",
                "selected_features_",
                "selected_feature_names_",
                "ranking_"
            ]
        )

        return pd.DataFrame({
            "feature": self.selected_feature_names_,
            "index": self.selected_features_,
            "rank": self.ranking_[self.support_]
        }).sort_values(["rank", "index"]).reset_index(drop=True)

class RFECVSelector(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        estimator=None,
        n_ybins=3,
        step=1,
        cv=3,
        scoring="r2",
        min_features_to_select=4,
        max_features_to_select=30,
        shuffle=True,
        random_state=RANDOM_STATE
    ):
        self.estimator = estimator
        self.n_ybins = n_ybins
        self.step = step
        self.cv = cv
        self.scoring = scoring
        self.min_features_to_select = min_features_to_select
        self.max_features_to_select = max_features_to_select
        self.shuffle = shuffle
        self.random_state = random_state

    def fit(self, X, y):
        X_in = X
        X_array = np.asarray(X)
        y_array = np.asarray(y).ravel()

        ybin = pd.qcut(
            y_array,
            q=self.n_ybins,
            labels=False,
            duplicates="drop"
        )

        base_estimator = (
            clone(self.estimator)
            if self.estimator is not None
            else RandomForestRegressor(
                random_state=self.random_state,
                n_estimators=400,
                n_jobs=1
            )
        )

        skfold = StratifiedKFold(
            n_splits=self.cv,
            shuffle=self.shuffle,
            random_state=self.random_state
        )

        cv_split = list(skfold.split(X_array, ybin))

        self.selector_ = RFECV(
            estimator=base_estimator,
            step=self.step,
            cv=cv_split,
            scoring=self.scoring,
            min_features_to_select=self.min_features_to_select,
            n_jobs=-1
        )

        self.selector_.fit(X_array, y_array)

        ranking = self.selector_.ranking_.copy()

        # Número ótimo escolhido pelo RFECV
        n_rfecv = int(np.sum(self.selector_.support_))

        # Limita ao máximo permitido, mas permite menos de max_features_to_select
        n_keep = min(
            n_rfecv,
            self.max_features_to_select,
            X_array.shape[1]
        )

        # Garante que nunca fique abaixo do mínimo
        n_keep = max(n_keep, self.min_features_to_select)

        top_idx = np.argsort(ranking)[:n_keep]

        support = np.zeros(X_array.shape[1], dtype=bool)
        support[top_idx] = True

        self.support_ = support
        self.selected_features_ = top_idx
        self.n_selected_features_ = len(top_idx)
        self.ranking_ = ranking
        self.n_rfecv_features_ = n_rfecv

        if hasattr(X_in, "columns"):
            self.feature_names_in_ = np.asarray(X_in.columns)
            self.selected_feature_names_ = self.feature_names_in_[self.support_]
        else:
            self.feature_names_in_ = None
            self.selected_feature_names_ = self.selected_features_

        return self

    def transform(self, X):
        check_is_fitted(self, ["support_", "selected_features_"])

        if hasattr(X, "loc") and self.feature_names_in_ is not None:
            return X.loc[:, self.selected_feature_names_]

        return np.asarray(X)[:, self.selected_features_]

    def get_support(self, indices=False):
        check_is_fitted(self, ["support_"])

        if indices:
            return self.selected_features_

        return self.support_

    def get_feature_summary(self):
        check_is_fitted(
            self,
            [
                "support_",
                "selected_features_",
                "selected_feature_names_",
                "ranking_"
            ]
        )

        return pd.DataFrame({
            "feature": self.selected_feature_names_,
            "index": self.selected_features_,
            "rank": self.ranking_[self.support_]
        }).sort_values(["rank", "index"]).reset_index(drop=True)

class KBestSelector(BaseEstimator, TransformerMixin):
    """
    KBest selector with internal CV to choose the best k.

    kmax = maximum number of features tested.
    kmin = minimum number of features tested.
    kstep = step between k values.

    score_func:
        - "mutual_info"
        - "f_regression"
    """

    def __init__(
        self,
        kmax=30,
        kmin=4,
        kstep=3,
        score_func="mutual_info",
        estimator=None,
        cv=3,
        scoring="r2",
        n_ybins=3,
        shuffle=True,
        random_state=RANDOM_STATE
    ):
        self.kmax = kmax
        self.kmin = kmin
        self.kstep = kstep
        self.score_func = score_func
        self.estimator = estimator
        self.cv = cv
        self.scoring = scoring
        self.n_ybins = n_ybins
        self.shuffle = shuffle
        self.random_state = random_state

    def _get_score_func(self):
        if self.score_func == "mutual_info":
            return lambda X, y: mutual_info_regression(
                X,
                y,
                random_state=self.random_state
            )

        if self.score_func == "f_regression":
            return f_regression

        raise ValueError(
            "score_func must be either 'mutual_info' or 'f_regression'."
        )

    def _get_cv(self, X_array, y_array):
        if self.n_ybins is None:
            return KFold(
                n_splits=self.cv,
                shuffle=self.shuffle,
                random_state=self.random_state
            )

        ybin = pd.qcut(
            y_array,
            q=self.n_ybins,
            labels=False,
            duplicates="drop"
        )

        skfold = StratifiedKFold(
            n_splits=self.cv,
            shuffle=self.shuffle,
            random_state=self.random_state
        )

        return list(skfold.split(X_array, ybin))

    def fit(self, X, y):
        X_array = np.asarray(X)
        y_array = np.asarray(y).ravel()

        n_features = X_array.shape[1]

        k_max = min(self.kmax, n_features)
        k_min = min(self.kmin, k_max)

        if k_min < 1:
            raise ValueError("kmin must be >= 1.")

        if self.kstep < 1:
            raise ValueError("kstep must be >= 1.")

        k_values = list(range(k_min, k_max + 1, self.kstep))

        if k_max not in k_values:
            k_values.append(k_max)

        base_estimator = (
            clone(self.estimator)
            if self.estimator is not None
            else Ridge(alpha=1.0)
        )

        cv_split = self._get_cv(X_array, y_array)

        self.cv_results_ = []

        best_score = -np.inf
        best_k = None

        for k in k_values:
            selector = SelectKBest(
                score_func=self._get_score_func(),
                k=k
            )

            pipe = Pipeline([
                ("selector", selector),
                ("model", clone(base_estimator))
            ])

            scores = cross_val_score(
                pipe,
                X_array,
                y_array,
                cv=cv_split,
                scoring=self.scoring
            )

            mean_score = np.mean(scores)
            std_score = np.std(scores)

            self.cv_results_.append({
                "k": k,
                "mean_score": mean_score,
                "std_score": std_score,
                "scores": scores
            })

            if mean_score > best_score:
                best_score = mean_score
                best_k = k

        self.best_k_ = best_k
        self.best_cv_score_ = best_score

        self.k_best_ = SelectKBest(
            score_func=self._get_score_func(),
            k=self.best_k_
        )

        self.k_best_.fit(X_array, y_array)

        self.support_ = self.k_best_.get_support().copy()
        self.selected_features_ = np.where(self.support_)[0]
        self.n_selected_features_ = len(self.selected_features_)
        self.scores_ = self.k_best_.scores_.copy()

        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns)
            self.selected_feature_names_ = self.feature_names_in_[self.support_]
        else:
            self.feature_names_in_ = None
            self.selected_feature_names_ = self.selected_features_

        return self

    def transform(self, X):
        check_is_fitted(self, ["support_", "selected_features_"])

        if hasattr(X, "loc") and self.feature_names_in_ is not None:
            return X.loc[:, self.selected_feature_names_]

        return np.asarray(X)[:, self.selected_features_]

    def get_support(self, indices=False):
        check_is_fitted(self, ["support_"])

        if indices:
            return self.selected_features_

        return self.support_

    def get_feature_summary(self):
        check_is_fitted(
            self,
            [
                "support_",
                "selected_features_",
                "selected_feature_names_",
                "scores_"
            ]
        )

        return pd.DataFrame({
            "feature": self.selected_feature_names_,
            "index": self.selected_features_,
            "score": self.scores_[self.support_]
        }).sort_values("score", ascending=False).reset_index(drop=True)

    def get_cv_results(self):
        check_is_fitted(self, ["cv_results_"])

        return pd.DataFrame([
            {
                "k": r["k"],
                "mean_score": r["mean_score"],
                "std_score": r["std_score"]
            }
            for r in self.cv_results_
        ]).sort_values("mean_score", ascending=False).reset_index(drop=True)