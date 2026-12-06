import streamlit as st
import requests, pandas as pd, numpy as np, plotly.graph_objects as go
import sqlite3, time, math
from datetime import datetime, timezone
st.set_page_config(page_title='Oracle V2',page_icon='◈',layout='wide')
BASE='https://api.elections.kalshi.com/trade-api/v2'
COINS={'BTC':'KXBTC15M','ETH':'KXETH15M','SOL':'KXSOL15M','XRP':'KXXRP15M','DOGE':'KXDOGE15M','BNB':'KXBNB15M','HYPE':'KXHYPE15M'}
DB='oracle_v2_research.sqlite3'
@st.cache_data(ttl=5)
def fetch(url,params=None):
    r=requests.get(url,params=params,timeout=8);r.raise_for_status();return r.json(),time.time()
def quote(m,k):
    try:
        v=float(m[k+'_dollars']) if m.get(k+'_dollars') is not None else float(m[k])/100
        return v if math.isfinite(v) and 0<=v<=1 else None
    except (KeyError,ValueError,TypeError):return None
def decide(gap,noise,left,up,down,spread,fresh):
    if not fresh or noise<=0 or not 60<=left<=600 or None in (up,down,spread) or not 0<=spread<=.04:return 'WAIT'
    # Uncalibrated research hypothesis, not a probability estimate.
    threshold=2*noise*math.sqrt(max(left/60,1))
    if gap>threshold and .20<=up<=.75:return 'UP'
    if gap<-threshold and .20<=down<=.75:return 'DOWN'
    return 'WAIT'
def journal(m,side,entry,bid,left):
    with sqlite3.connect(DB,timeout=10) as c:
        c.execute('CREATE TABLE IF NOT EXISTS trials(ticker TEXT PRIMARY KEY, side TEXT, entry REAL, opened REAL, closes REAL, exit REAL, reason TEXT, result TEXT)')
        if side!='WAIT':c.execute('INSERT OR IGNORE INTO trials VALUES(?,?,?,?,?,NULL,NULL,NULL)',(m['ticker'],side,entry,time.time(),pd.Timestamp(m['close_time']).timestamp()))
        row=c.execute('SELECT side,entry,exit FROM trials WHERE ticker=?',(m['ticker'],)).fetchone()
        if row and row[2] is None:
            b=quote(m,'yes_bid' if row[0]=='UP' else 'no_bid')
            if b is not None and (b>=.85 or b<=row[1]-.15):c.execute('UPDATE trials SET exit=?,reason=? WHERE ticker=? AND exit IS NULL',(b,'target' if b>=.85 else 'stop',m['ticker']))
        return pd.read_sql_query('SELECT * FROM trials ORDER BY opened DESC',c)
def settle(df):
    for ticker in df.loc[(df.closes<time.time()) & df.result.isna(),'ticker'].head(5):
        try:
            m,_=fetch(BASE+'/markets/'+ticker); result=m['market'].get('result')
            if result not in ('yes','no'):continue
            with sqlite3.connect(DB,timeout=10) as c:
                c.execute("UPDATE trials SET result=?, exit=COALESCE(exit,CASE WHEN (side='UP' AND ?='yes') OR (side='DOWN' AND ?='no') THEN 1.0 ELSE 0.0 END), reason=COALESCE(reason,'settlement') WHERE ticker=?",(result,result,result,ticker))
        except (requests.RequestException,KeyError,ValueError):continue
st.markdown('''<style>.block-container{padding-top:1.5rem;max-width:1100px}.quotes{display:grid;grid-template-columns:1fr 1fr;gap:10px}.q{background:#162130;color:#e2e8f0;padding:14px;border-radius:12px}.q b{font-size:30px;display:block}</style>''',unsafe_allow_html=True)
st.title('◈ ORACLE V2')
coin=st.selectbox('Crypto · 15M',list(COINS)); span=st.radio('Chart range',['FIXED','15M','1H','4H'],horizontal=True)
ema=st.checkbox('Show EMA 9 / 21',True); paper=st.checkbox('Enable experimental paper logging',False)
@st.fragment(run_every=5)
def terminal():
    try:
        data,market_at=fetch(BASE+'/markets',{'series_ticker':COINS[coin],'status':'open','limit':100});now=pd.Timestamp.now(tz='UTC')
        active=[m for m in data['markets'] if m['ticker'].startswith(COINS[coin]+'-') and pd.Timestamp(m['open_time'])<=now<pd.Timestamp(m['close_time'])]
        if len(active)!=1:raise ValueError('Expected exactly one active matching contract')
        m=active[0];target=float(m['floor_strike']);left=int((pd.Timestamp(m['close_time'])-now).total_seconds())
        if not math.isfinite(target) or target<=0:raise ValueError('Invalid target')
        up,down,bid,nbid=[quote(m,k) for k in ('yes_ask','no_ask','yes_bid','no_bid')]
        fmt=lambda x:'—' if x is None else f'{x*100:.0f}¢'
        st.subheader(f'{left//60:02d}:{left%60:02d} remaining');st.caption(m['ticker']+' · '+m.get('title',''))
        st.markdown(f'<div class="quotes"><div class="q">UP ask<b>{fmt(up)}</b>Bid {fmt(bid)}</div><div class="q">DOWN ask<b>{fmt(down)}</b>Bid {fmt(nbid)}</div></div>',unsafe_allow_html=True)
        root=f'https://api.exchange.coinbase.com/products/{coin}-USD'
        tick,_=fetch(root+'/ticker'); raw,_=fetch(root+'/candles',{'granularity':60})
        px=float(tick['price']); age=(pd.Timestamp.now(tz='UTC')-pd.Timestamp(tick['time'])).total_seconds(); mage=time.time()-market_at
        d=pd.DataFrame(raw,columns=['time','low','high','open','close','volume']).sort_values('time');d['time']=pd.to_datetime(d.time,unit='s',utc=True);d=d.drop_duplicates('time');d['ema9']=d.close.ewm(span=9).mean();d['ema21']=d.close.ewm(span=21).mean()
        candle_age=(pd.Timestamp.now(tz='UTC')-d.time.iloc[-1]).total_seconds();gap=px-target
        fresh=math.isfinite(px) and px>0 and -2<=age<=20 and 0<=mage<=15 and 0<=candle_age<=120 and len(d)>=30 and abs(gap)/target<.10 and None not in (up,down,bid,nbid) and bid<=up and nbid<=down and left>0
        st.metric(f'{coin}/USD · Coinbase proxy',f'${px:,.4f}',f'{gap:+,.4f} vs target');st.caption(f'Target ${target:,.4f} · Exchange trade age {age:.0f}s · Kalshi response age {mage:.0f}s (not quote age)')
        st.caption('Coinbase is not the official settlement index. Contract rules and proxy basis are not independently verified.')
        if not fresh:st.error('Data integrity gate failed — WAIT')
        view=d[d.time>=pd.Timestamp(m['open_time'])] if span=='FIXED' else d.tail({'15M':15,'1H':60,'4H':240}[span]);fig=go.Figure();fig.add_scatter(x=view.time,y=view.close,name='Coinbase candle close',line=dict(color='#60a5fa'));fig.add_scatter(x=[pd.Timestamp(tick['time'])],y=[px],name='Latest exchange trade',mode='markers',marker=dict(color='#34d399',size=10));fig.add_hline(y=target,line_dash='dash',line_color='#fbbf24',annotation_text='Target')
        if ema:
            for k in ('ema9','ema21'):fig.add_scatter(x=view.time,y=view[k],name=k.upper())
        fig.update_layout(template='plotly_dark',height=350,margin=dict(l=5,r=5,t=10,b=5),legend=dict(orientation='h',y=-.2),yaxis=dict(tickformat=',.4f'));st.plotly_chart(fig,use_container_width=True,config={'displayModeBar':False})
        noise=float(d.close.diff().tail(30).std());spread=max(up-bid,down-nbid) if None not in (up,down,bid,nbid) else None
        side=decide(gap,noise,left,up,down,spread,fresh);st.subheader('Experimental signal: '+side);st.caption('Unvalidated distance/volatility rule. Live-money decision: WAIT. No calibrated probability or fee-adjusted edge.')
        if paper and fresh:
            df=journal(m,side,up if side=='UP' else down,bid,left);settle(df)
        with st.expander('Research journal'):
            with sqlite3.connect(DB) as c:
                try:df=pd.read_sql_query('SELECT * FROM trials ORDER BY opened DESC',c)
                except pd.errors.DatabaseError:df=pd.DataFrame()
            if len(df):
                done=df[df.result.notna()];wins=((done.side=='UP')==(done.result=='yes')).sum();st.write(f'Settled directional calls: {wins}/{len(done)}');df['gross_pnl_per_contract']=df.exit-df.entry;st.dataframe(df);st.download_button('Export CSV',df.to_csv(index=False),'oracle_v2_journal.csv','text/csv')
            else:st.info('No recorded trials yet.')
            st.caption('Local SQLite only; export regularly. Simulated quote fills, no fees or slippage. Runs while session is active; not a background worker.')
    except Exception as e:st.error(f'WAIT — feed or processing failure: {e}')
terminal()
