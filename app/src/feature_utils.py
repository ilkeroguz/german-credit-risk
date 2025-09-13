import pandas as pd
import numpy as np

def feature_engineering(df):
    mapping = {'little': 1, 'moderate': 2, 'rich': 3, 'quite rich': 4}
    df['Age_log'] = np.log1p(df['Age'])
    df['CreditAmount_log'] = np.log1p(df['Credit amount'])
    df['Credit_per_Duration'] = df['Credit amount'] / df['Duration']
    df['Financial_status'] = df['Saving accounts'] + df['Checking account']
    df['Saving accounts'] = df['Saving accounts'].map(mapping).fillna(0)
    df['Checking account'] = df['Checking account'].map(mapping).fillna(0)
    df['Financial_status'] = df['Saving accounts'] + df['Checking account']
    df['Age_bin'] = pd.cut(df['Age'], bins=[18,25,35,50,65,100], labels=False)
    df['Duration_bin'] = pd.cut(df['Duration'], bins=[0,12,24,36,48,60,72], labels=False)
    df['Credit_Financial_Ratio'] = df['Credit amount'] / (1 + df['Financial_status'])
    df['Age_Financial'] = df['Age'] * df['Financial_status']
    return df