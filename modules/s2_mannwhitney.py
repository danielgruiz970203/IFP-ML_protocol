import numpy as np
import pandas as pd
import sys

def mannwhitney(data,descriptor, path_file = './', verbose=False):
  ## Inspirado em: https://machinelearningmastery.com/nonparametric-statistical-significance-tests-in-python/
    from numpy.random import seed
    from numpy.random import randn
    from scipy.stats import mannwhitneyu

# Semear o gerador de números aleatórios
    seed(1)

# ativos e inativos
    selection = [descriptor, 'classe_bioatividade']
    df = data[selection]
    ativo = df[df.classe_bioatividade == 'Ativo']
    ativo = ativo[descriptor]

    selection = [descriptor, 'classe_bioatividade']
    df = data[selection]
    inativo = df[df.classe_bioatividade == 'Inativo']
    inativo = inativo[descriptor]

# comparar amostras
    stat, p = mannwhitneyu(ativo, inativo)
    print('Statistics=%.3f, p=%.3f' % (stat, p))

# interpretar
    alpha = 0.05
    if p > alpha:
      interpretation = 'Mesma distribuição (fail to reject H0)'
    else:
      interpretation = 'Diferentes distribuições (reject H0)'

    results = pd.DataFrame({'Descriptor':descriptor,
                            'Statistics':stat,
                            'p':p,
                            'alpha':alpha,
                            'Interpretation':interpretation}, index=[0])
    filename = 'mannwhitneyu_' + descriptor + '.csv'
    results.to_csv(f"{path_file}'/'{folder}'/'{filename}")

    return print(results)

if __name__ == "__main__":
    data = sys.argv[1]
    descriptor = sys.argv[2]
    mannwhitney(data,descriptor, verbose=False)