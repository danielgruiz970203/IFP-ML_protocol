import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import sys

EXTENSIONS = {"tsv":"\t","csv":";"}

def AddActivityClass(df,activity,min=6.5,max=6.5):
    ## Atribuindo a classe dos compostos: ativo: pKi >= 7; inativo = pKi < 6; Intermediário: pKi--> 6-7
    ## A Variável de interesse é sempre "standard_value"
    ## 100 nM  -->  0,1 uM -->  0,0000001 M = 1 x 10^-7  -->  ~ 7
    ## 1000 nM  -->  1 uM -->  0,0000001 M = 1 x 10^-6  -->  ~ 6
    classe_bioatividade = []
    for i in df[activity]:
        if float(i) <= min:
            classe_bioatividade.append("Inativo")
        elif float(i) > max:
            classe_bioatividade.append("Ativo")
        else:
            classe_bioatividade.append("Intermediário")
    df['classe_bioatividade'] = classe_bioatividade
    print(np.unique(df['classe_bioatividade'],return_counts = True))
    return df
    
def ChartActivityClass(df,db_name):
    # Chart Style 
    sns.set(style='ticks')
    # Construindo o gráfico

    plt.figure(figsize=(5.5, 5.5))
    sns.countplot(x='classe_bioatividade', data=df, edgecolor='black')
    plt.xlabel('Classe de bioatividade', fontsize=14, fontweight='bold')
    plt.ylabel('Frequência', fontsize=14, fontweight='bold')


    ## Salvando o gráfico no formato pdf
    plt.savefig(f"./{db_name}_plot_bioactivity_class.pdf")


def ChartBox (df,db_name,descriptor):
    ## Construindo o gráfico

    plt.figure(figsize=(5.5, 5.5))
    sns.boxplot(x = 'classe_bioatividade', y = descriptor, data = df)
    plt.xlabel('Classe de bioatividade', fontsize=14, fontweight='bold')
    plt.ylabel(activity, fontsize=14, fontweight='bold')

    ## Salvando o gráfico
    plt.savefig(f'./{db_name}_boxplot_{descriptor}.pdf')

def ChartScatter(df, db_name, activity, x1, x2):
    ## Criando o scatter plot do peso molecular versus LogP
    plt.figure(figsize=(5.5, 5.5))
    try:
        sns.scatterplot(x=x1, y=x2, data=df, hue='classe_bioatividade', size=activity, edgecolor='black', alpha=0.7)
    except :
        df_class = AddActivityClass(df, activity, min, max)
        sns.scatterplot(x=x1, y=x2, data=df_class, hue='classe_bioatividade', size=activity, edgecolor='black', alpha=0.7)    

    plt.xlabel(x1, fontsize=14, fontweight='bold')
    plt.ylabel(x2, fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0)
    plt.savefig(f"./{db_name}_plot_{x1}_vs_{x2}.pdf")

def AddGraphActivityClass (df_file,activity,min,max):
    db_name,extension = df_file.split(".")[0] , df_file.split(".")[-1]
    separador = EXTENSIONS[extension]

    df = pd.read_csv(df_file, sep=separador,index_col=0)
    df_class = AddActivityClass(df, activity, min, max)
    ChartActivityClass(df_class,db_name,activity)
    ChartScatter(df_class,db_name)
    ChartBox(df_class,db_name,)

if __name__ == "__main__":

    df_file = sys.argv[1]
    activity = sys.argv[2]
    min = sys.argv[3]
    max = sys.argv[4]
    AddGraphActivityClass(df_file,activity,min,max)