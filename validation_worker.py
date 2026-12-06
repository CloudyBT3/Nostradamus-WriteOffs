import time
from datetime import datetime,timezone
import pandas as pd
from trading_engine import scan,fetch
from validation import load,JOURNAL,COLS

def now(): return datetime.now(timezone.utc).isoformat()
def main():
    j=load()
    for i in j.index[~j.result.isin(['yes','no'])][:50]:
        try:
            m=fetch('/markets/'+j.at[i,'ticker']).get('market',{})
            if m.get('status') in ('settled','finalized') and m.get('result') in ('yes','no'):
                j.at[i,'result']=m['result']; j.at[i,'settled_at']=now()
        except Exception as e: print('Settlement check failed:',e); break
        time.sleep(.5)
    j.to_csv(JOURNAL,index=False)
    df=scan(2); seen=set(j.ticker); rows=[]
    for _,m in df.sort_values('Volume',ascending=False).iterrows():
        if m.Ticker in seen or m.Spread>.10: continue
        rows.append([m.Ticker,now(),(m['YES bid']+m['YES ask'])/2,m['YES ask'],m['NO ask'],'','']); seen.add(m.Ticker)
        if len(rows)>=20: break
    pd.concat([j,pd.DataFrame(rows,columns=COLS)],ignore_index=True).to_csv(JOURNAL,index=False)
    print('New baseline observations:',len(rows),'Scan:',df.attrs)
if __name__=='__main__': main()
