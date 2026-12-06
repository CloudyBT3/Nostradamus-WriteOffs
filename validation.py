from pathlib import Path
import pandas as pd
JOURNAL=Path('validation_journal.csv')
COLS=['ticker','observed_at','probability','yes_ask','no_ask','result','settled_at']
def load():
    return pd.read_csv(JOURNAL,dtype={'result':str}) if JOURNAL.exists() else pd.DataFrame(columns=COLS)
def metrics(j):
    s=j[j.result.isin(['yes','no'])].copy()
    if s.empty: return {'settled':0,'accuracy':None,'brier':None}
    y=s.result.eq('yes').astype(int); p=s.probability.astype(float)
    return {'settled':len(s),'accuracy':float(((p>=.5)==y).mean()),'brier':float(((p-y)**2).mean())}
