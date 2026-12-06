import time
import math
import requests
import pandas as pd
BASE='https://api.elections.kalshi.com/trade-api/v2'
COLS=['Ticker','Market','YES bid','YES ask','NO ask','Spread','Volume','Decision','Reason']
def fetch(path, params=None):
    for attempt in range(5):
        try:
            r=requests.get(BASE+path,params=params,timeout=20)
            if r.status_code not in (429,500,502,503,504):
                r.raise_for_status(); return r.json()
            if attempt==4: r.raise_for_status()
            try: delay=float(r.headers.get('Retry-After',0))
            except ValueError: delay=0
            time.sleep(max(delay,2**attempt))
        except (requests.Timeout,requests.ConnectionError):
            if attempt==4: raise
            time.sleep(2**attempt)
def price(m,k):
    try:
        v=m.get(k+'_dollars'); x=float(v) if v is not None else float(m[k])/100
        return x if math.isfinite(x) and 0<=x<=1 else None
    except (KeyError,TypeError,ValueError): return None
def scan(pages=3):
    rows=[]; cursor=None; seen=set(); stats={'fetched':0,'excluded':0,'pages':0,'warning':''}
    for _ in range(pages):
        params={'status':'open','limit':200,'mve_filter':'exclude'}
        if cursor: params['cursor']=cursor
        try: data=fetch('/markets',params)
        except requests.RequestException as e:
            if not stats['pages']: raise
            stats['warning']=str(e); break
        stats['pages']+=1
        for m in data.get('markets',[]):
            stats['fetched']+=1
            t=m.get('ticker'); b,a,n=[price(m,k) for k in ('yes_bid','yes_ask','no_ask')]
            try: v=float(m.get('volume_fp') or m.get('volume') or 0)
            except (ValueError,TypeError): v=0
            if not t or t in seen or m.get('mve_collection_ticker') or m.get('mve_selected_legs') or 'MULTIGAME' in t.upper() or None in (b,a,n) or not (0<b<=a<1 and 0<n<1) or not math.isfinite(v) or v<=0:
                stats['excluded']+=1; continue
            seen.add(t); rows.append(dict(zip(COLS,[t,m.get('title'),b,a,n,round(a-b,4),v,'WAIT','Independent probability not verified'])))
        nxt=data.get('cursor')
        if not nxt or nxt==cursor: break
        cursor=nxt; time.sleep(1)
    df=pd.DataFrame(rows,columns=COLS); df.attrs.update(stats); return df
