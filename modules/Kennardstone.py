#seleção dos conjuntos treino e test metodo Kennard-Stone######################################################
import sys
import numpy as np
from scipy.spatial.distance import cdist

def tanimoto_binary_distance(x, y):
    x = np.asarray(x, dtype=bool)
    y = np.asarray(y, dtype=bool)

    union = np.logical_or(x, y).sum()

    if union == 0:
        return 0.0

    intersection = np.logical_and(x, y).sum()

    return 1.0 - intersection / union

def tanimoto_count_distance(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if np.any(x < 0) or np.any(y < 0):
        raise ValueError("As contagens devem ser não negativas.")

    union = np.maximum(x, y).sum()

    if union == 0:
        return 0.0

    intersection = np.minimum(x, y).sum()

    return 1.0 - intersection / union

def max_min_distance_split(distance, train_size):
    """Seleciona amostras pelo critério máximo da distância mínima."""
    distance = np.asarray(distance, dtype=float)

    if distance.ndim != 2:
        raise ValueError(
            "distance deve ser uma matriz bidimensional."
        )

    if distance.shape[0] != distance.shape[1]:
        raise ValueError(
            "distance deve ser uma matriz quadrada."
        )

    if not np.isfinite(distance).all():
        raise ValueError(
            "A matriz de distâncias contém NaN ou infinito."
        )

    n_samples = distance.shape[0]

    if not 2 <= train_size <= n_samples:
        raise ValueError(
            "train_size deve estar entre 2 e o número de amostras."
        )

    # Evita selecionar a mesma amostra como o primeiro par
    initial_distance = distance.copy()
    np.fill_diagonal(initial_distance, -np.inf)

    first, second = np.unravel_index(
        np.argmax(initial_distance),
        initial_distance.shape,
    )

    selected = [int(first), int(second)]

    remaining = [
        index
        for index in range(n_samples)
        if index not in selected
    ]

    while len(selected) < train_size:
        # Distâncias das amostras selecionadas às restantes
        distances_to_selected = distance[
            np.ix_(selected, remaining)
        ]

        # Para cada candidata, encontra sua distância mínima
        # em relação ao conjunto já selecionado
        minimum_distances = distances_to_selected.min(axis=0)

        # Seleciona a candidata com a maior distância mínima
        next_position = int(np.argmax(minimum_distances))
        next_sample = remaining.pop(next_position)

        selected.append(next_sample)

    return selected, remaining

def kennardstone(spectra, test_size=0.3, metric='euclidean', *args, **kwargs):
    """Kennard Stone Sample Split method
    Parameters
    ----------
    spectra: ndarray, shape of i x j
        i spectrums and j variables (wavelength/wavenumber/ramam shift and so on)
    test_size : float, int
        if float, then round(i x (1-test_size)) spectrums are selected as test data, by default 0.25
        if int, then test_size is directly used as test data size
    metric : str, optional
        The distance metric to use, by default 'euclidean'
        See scipy.spatial.distance.cdist for more infomation
    Returns
    -------
    select_pts: list
        index of selected spetrums as train data, index is zero based
    remaining_pts: list
        index of remaining spectrums as test data, index is zero based
    References
    --------
    Kennard, R. W., & Stone, L. A. (1969). Computer aided design of experiments.
    Technometrics, 11(1), 137-148. (https://www.jstor.org/stable/1266770)
    """

    if test_size < 1:
        train_size = round(spectra.shape[0] * (1 - test_size))
    else:
        train_size = spectra.shape[0] - round(test_size)

    if train_size > 2:
        if metric == "tanimoto_bin":
            distance = cdist(spectra, spectra, metric=tanimoto_binary_distance, *args, **kwargs)
        elif metric == "tanimoto_cnt":
            distance = cdist(spectra, spectra, metric=tanimoto_count_distance, *args, **kwargs)
        else:        
            distance = cdist(spectra, spectra, metric=metric, *args, **kwargs)
        select_pts, remaining_pts = max_min_distance_split(distance, train_size)
    else:
        raise ValueError("train sample size should be at least 2")

    return select_pts, remaining_pts


if __name__ == "__main__":
    X = sys.argv[1]
    test_size = sys.argv[2]
    kennardstone(X, test_size)
