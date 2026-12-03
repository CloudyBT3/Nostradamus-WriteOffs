"""Oracle 15: prospective paper research, no order execution."""
import os, math, sqlite3
from datetime import datetime, timezone
import requests
import pandas as pd
import numpy as np
import streamlit as st

MINUTES = (5, 8, 10, 11, 12, 13)
VERSION = 'proxy-normal-v1'
ROOT = 'https://external-api.kalshi.com/trade-api/v2'

def get(url, params=None):
    r = requests.get(url, params=params, timeout=12)
    r.raise_for_status()
    return r.json()

def db_open():
    db = sqlite3.connect(os.getenv('ORACLE15_DB', 'oracle15.sqlite3'), timeout=15)
    db.execute('''CREATE TABLE IF NOT EXISTS observations (ticker TEXT, minute INTEGER, version TEXT, recorded TEXT, close_time TEXT, benchmark REAL, spot REAL, sigma REAL, p_up REAL, yes_ask REAL, no_ask REAL, side TEXT, cost REAL, fee REAL, edge REAL, flag TEXT, result TEXT, verified TEXT, PRIMARY KEY(ticker,minute,version))''')
    return db

def ask(m, side):
    v = m.get(side+'_ask_dollars')
    if v is None:
        v = m.get(side+'_ask')
        v = float(v)/100 if v is not None else None
    return float(v) if v is not None and 0 < float(v) < 1 else None

def forecast(benchmark, spot, sigma, seconds):
    if min(benchmark,spot,sigma,seconds)<=0: raise ValueError('Invalid model inputs')
    z=math.log(spot/benchmark)/(sigma*math.sqrt(seconds/60))
    return .5*(1+math.erf(z/math.sqrt(2)))

def cycle(db):
    now=pd.Timestamp.now(tz='UTC')
    pending=db.execute("SELECT DISTINCT ticker FROM observations WHERE result IS NULL AND close_time <= ? LIMIT 10",(now.isoformat(),)).fetchall()
    for (ticker,) in pending:
        m=get(ROOT+'/markets/'+ticker)['market']
        if m.get('status') in ('settled','finalized') and m.get('result') in ('yes','no'):
            db.execute('UPDATE observations SET result=?, verified=? WHERE ticker=? AND result IS NULL',(m['result'],pd.Timestamp.now(tz='UTC').isoformat(),ticker))
            db.commit()
    now=pd.Timestamp.now(tz='UTC'); start=now.floor('15min'); end=start+pd.Timedelta(minutes=15)
    minute=int((now-start).total_seconds()//60)
    if minute not in MINUTES: return 'Waiting for next research minute.'
    markets=get(ROOT+'/markets',{'series_ticker':'KXBTC15M','status':'open','limit':100})['markets']
    matches=[m for m in markets if pd.to_datetime(m.get('close_time'),utc=True,errors='coerce')==end]
    if len(matches)!=1: return 'No unique matching market.'
    m=get(ROOT+'/markets/'+matches[0]['ticker'])['market']; ticker=m['ticker']
    rules=(m.get('rules_primary') or '').lower()
    if not ticker.startswith('KXBTC15M-') or m.get('strike_type')!='greater_or_equal' or not all(x in rules for x in ('brti','sixty seconds','at least')) or m.get('status') not in ('active','open'): return 'Settlement rules not verified; skipped.'
    for stamp in (start,end):
        if 'before '+stamp.tz_convert('America/New_York').strftime('%I:%M %p').lstrip('0').lower() not in rules: return 'Rule times do not match; skipped.'
    if db.execute('SELECT 1 FROM observations WHERE ticker=? AND minute=? AND version=?',(ticker,minute,VERSION)).fetchone(): return 'Research minute already recorded.'
    raw=get('https://api.exchange.coinbase.com/products/BTC-USD/candles',{'granularity':60,'start':(start-pd.Timedelta(minutes=90)).isoformat(),'end':now.isoformat()})
    frame=pd.DataFrame(raw,columns=['time','low','high','open','close','volume']); frame.index=pd.to_datetime(frame.time,unit='s',utc=True); frame=frame.sort_index(); frame=frame[~frame.index.duplicated()]; frame=frame[frame.index+pd.Timedelta(minutes=1)<=now]
    benchmark_time=start-pd.Timedelta(minutes=1)
    if benchmark_time not in frame.index or frame.empty or frame.index[-1]!=now.floor('min')-pd.Timedelta(minutes=1): return 'Missing or stale proxy candles; skipped.'
    recent=frame.tail(31)
    if len(recent)!=31 or not (recent.index.to_series().diff().dropna()==pd.Timedelta(minutes=1)).all(): return 'Incomplete volatility history; skipped.'
    benchmark=float(frame.loc[benchmark_time,'close']); spot=float(recent.close.iloc[-1]); sigma=float(np.log(recent.close).diff().dropna().std())
    # Refresh quotes after candles; reject if the sampling minute has passed.
    m=get(ROOT+'/markets/'+ticker)['market']; recorded=pd.Timestamp.now(tz='UTC')
    if recorded.floor('min')!=now.floor('min') or recorded>=end or m.get('status') not in ('active','open'): return 'Sampling minute expired; skipped.'
    p=forecast(benchmark,spot,sigma,(end-recorded).total_seconds()); yes,no=ask(m,'yes'),ask(m,'no')
    candidates=[]
    for side,prob,cost in [('yes',p,yes),('no',1-p,no)]:
        if cost is not None:
            fee=math.ceil(7*cost*(1-cost))/100 # illustrative general taker fee, one contract
            candidates.append((prob-cost-fee,side,cost,fee))
    edge,side,cost,fee=max(candidates) if candidates else (None,None,None,None)
    flag='FLAG' if edge is not None and edge>=.05 else 'WAIT'
    db.execute('INSERT OR IGNORE INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(ticker,minute,VERSION,recorded.isoformat(),end.isoformat(),benchmark,spot,sigma,p,yes,no,side,cost,fee,edge,flag,None,None)); db.commit()
    return f'Saved minute {minute}: {flag} (unvalidated proxy).'

def show():
    st.header('🔮 Oracle 15 — The Settlement Edge')
    st.warning('Paper research only. Coinbase minute closes are NOT the official BRTI averages. Probabilities are uncalibrated; no QUALIFIED signals until independent validation. Fee estimate and quoted fills are hypothetical.')
    enabled=st.checkbox('Collect automatically while this page is open',value=False,key='oracle15_auto')
    if not hasattr(st,'fragment'): st.info('Automatic refresh unavailable on this Streamlit version; use manual refresh.')
    decorator=st.fragment(run_every=20 if enabled else None) if hasattr(st,'fragment') else lambda f:f
    @decorator
    def board():
        run=st.button('Collect / verify now',key='oracle15_run')
        try:
            with db_open() as db:
                if run or enabled:
                    try: st.info(cycle(db))
                    except (requests.RequestException,ValueError,KeyError,TypeError) as exc: st.warning(f'Feed unavailable or invalid: {type(exc).__name__}. No new prediction assumed.')
                frame=pd.read_sql_query('SELECT * FROM observations ORDER BY recorded DESC',db)
        except sqlite3.Error as exc:
            st.error(f'Journal unavailable: {exc}'); return
        st.metric('Unique recorded windows',frame.ticker.nunique()); st.caption('Target: 1,000 unique windows. Multiple minutes in one window are correlated.')
        settled=frame[frame.result.isin(['yes','no'])].copy()
        if not settled.empty:
            settled['correct']=np.where(settled.p_up>=.5,'yes','no')==settled.result
            settled['brier']=(settled.p_up-(settled.result=='yes').astype(int))**2
            settled['paper_pnl']=np.where(settled.side==settled.result,1.,0.)-settled.cost-settled.fee
            summary=settled.groupby('minute').agg(samples=('ticker','size'),accuracy=('correct','mean'),brier=('brier','mean'))
            flags=settled[settled.flag=='FLAG'].groupby('minute').paper_pnl.agg(['count','mean','sum']).rename(columns={'count':'flag_count','mean':'flag_mean_pnl','sum':'flag_total_pnl'})
            st.subheader('Settled results by entry minute'); st.dataframe(summary.join(flags),use_container_width=True)
        st.dataframe(frame,use_container_width=True)
        st.download_button('Export Oracle 15 journal',frame.to_csv(index=False),'oracle15_journal.csv','text/csv')
        st.caption('SQLite survives ordinary reruns but hosted disk may reset. Export regularly. No collection when the app sleeps or page is closed. Holdout validation and durable background hosting are not yet implemented.')
    board()

if __name__=='__main__':
    with db_open() as db: print(cycle(db))
