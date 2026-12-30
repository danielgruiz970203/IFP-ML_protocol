import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.utils.validation import check_is_fitted

class StabilitySelector(BaseEstimator, TransformerMixin):

    """
    Generic Stability Selection wrapper.
    Repeated 5-fold × 20 repetitions = 100 selections by default.
    If groups is provided in fit(), uses StratifiedGroupKFold.
    If groups is None, uses StratifiedKFold.

    The internal selector must implement:
        fit(X, y)
        get_support()
    """

    def __init__(
        self,
        selector,
        n_repeats=20,
        n_splits=5,
        threshold=0.80,
        max_features=20,
        min_features=4,
        n_ybins=3,
        random_state=0
    ):
        self.selector = selector
        self.n_repeats = n_repeats
        self.n_splits = n_splits
        self.threshold = threshold
        self.max_features = max_features
        self.min_features = min_features
        self.n_ybins = n_ybins
        self.random_state = random_state

    def _make_y_bins(self, y):
        y_array = np.asarray(y).ravel()
        try:
            ybin = pd.qcut(
                y_array,
                q=self.n_ybins,
                labels=False,
                duplicates="drop"
            )
        except ValueError:
            ybin = pd.cut(
                y_array,
                bins=min(self.n_ybins, len(np.unique(y_array))),
                labels=False
            )

        return np.asarray(ybin)

    def fit(self, X, y, groups=None):

        if isinstance(X, pd.DataFrame):
            Xdf = X.copy()
        else:
            Xdf = pd.DataFrame(
                np.asarray(X),
                columns=[f"x{i}" for i in range(np.asarray(X).shape[1])]
            )

        y_array = np.asarray(y).ravel()
        groups_array = None if groups is None else np.asarray(groups)
        n, p = Xdf.shape
        counts = np.zeros(p, dtype=int)
        total_selections = 0

        for rep in range(self.n_repeats):
            ybin = self._make_y_bins(y_array)
            if groups_array is None:
                splitter = StratifiedKFold(
                    n_splits=self.n_splits,
                    shuffle=True,
                    random_state=self.random_state + rep
                )

                split_iterator = splitter.split(Xdf, ybin)
            else:
                splitter = StratifiedGroupKFold(
                    n_splits=self.n_splits,
                    shuffle=True,
                    random_state=self.random_state + rep
                )

                split_iterator = splitter.split(Xdf, ybin, groups_array)

            for train_idx, _ in split_iterator:
                X_train = Xdf.iloc[train_idx, :]
                y_train = y_array[train_idx]
                selector_i = clone(self.selector)
                selector_i.fit(X_train, y_train)
                support_i = np.asarray(selector_i.get_support(), dtype=bool)
                if support_i.shape[0] != p:
                    raise ValueError(
                        "Selector get_support() returned a mask with "
                        f"length {support_i.shape[0]}, expected {p}."
                    )
                counts += support_i.astype(int)
                total_selections += 1

        freq = counts / total_selections
        self.freq_ = pd.Series(
            freq,
            index=Xdf.columns
        ).sort_values(ascending=False)

        selected = list(self.freq_[self.freq_ >= self.threshold].index)

        if len(selected) > self.max_features:
            selected = list(self.freq_.head(self.max_features).index)

        if len(selected) < self.min_features:
            selected = list(self.freq_.head(self.min_features).index)

        self.selected_features_ = np.array(selected)
        self.support_ = Xdf.columns.isin(self.selected_features_)
        self.total_selections_ = total_selections
        self.n_features_selected_ = len(self.selected_features_)
        return self

    def transform(self, X):
        check_is_fitted(self, ["selected_features_", "support_"])
        if isinstance(X, pd.DataFrame):
            Xdf = X.copy()
        else:
            Xdf = pd.DataFrame(
                np.asarray(X),
                columns=[f"x{i}" for i in range(np.asarray(X).shape[1])]
            )
        return Xdf.loc[:, self.selected_features_]
    def get_support(self, indices=False):
        check_is_fitted(self, ["support_"])
        if indices:
            return np.where(self.support_)[0]
        return self.support_
