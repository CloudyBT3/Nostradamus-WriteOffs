import requests
import pandas as pd
BASE='https://api.elections.kalshi.com/trade-api/v2'
def scan(pages=3):
    rows=[]; cursor=None
    for _ in range(pages):
        params={'status':'open','limit':200}
        if cursor: params['cursor']=cursor
        r=requests.get(BASE+'/markets',params=params,timeout=20); r.raise_for_status(); data=r.json()
        for m in data.get('markets',[]):
            def price(k):
                v=m.get(k+'_dollars'); return float(v) if v is not None else float(m[k])/100 if m.get(k) is not None else None
            bid,ask=price('yes_bid'),price('yes_ask')
            rows.append({'Ticker':m.get('ticker'),'Market':m.get('title'),'YES bid':bid,'YES ask':ask,'NO ask':price('no_ask'),'Spread':round(ask-bid,4) if bid is not None and ask is not None else None,'Volume':float(m.get('volume_fp') or m.get('volume') or 0),'Decision':'WAIT','Reason':'Independent probability not verified'})
        cursor=data.get('cursor')
        if not cursor: break
    return pd.DataFrame(rows)
