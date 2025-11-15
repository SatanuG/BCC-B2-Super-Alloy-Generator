from glob import glob
import pandas as pd

def load_all_csv(path):

    all_csv_files = glob(path+'*.csv')
    df_dict = {f.split('/')[-2]:pd.read_csv(f) for f in all_csv_files if len(pd.read_csv(f)) > 100}
    return df_dict
