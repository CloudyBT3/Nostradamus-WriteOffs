import math
from datetime import datetime, timezone
import requests
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

st.set_page_config(page_title='Oracle V2',layout='centered')
K='https://api.elections.kalshi.com/trade-api/v2'
C='https://api.exchange.coinbase.com'
COINS={'BTC':'KXBTC15M','ETH':'KXETH15M','SOL':'KXSOL15M','XRP':'KXXRP15M','DOGE':'KXDOGE15M','BNB':'KXBNB15M','HYPE':'KXHYPE15M'}

def get(url,params=None):
    with requests.Session() as s:
        s.mount('https://',HTTPAdapter(max_retries=Retry(total=1,backoff_factor=.5,status_forcelist=[500,502,503,504],respect_retry_after_header=False)))
        r=s.get(url,params=params,timeout=5,headers={'User-Agent':'OracleResearch/2.0','Cache-Control':'no-cache'})
        r.raise_for_status(); return r.json()

def number(v):
    try:
        n=float(v); return n if math.isfinite(n) else None
    except (ValueError,TypeError): return None

def quote(m,k):
    v=number(m.get(k+'_dollars'))
    if v is None:
        n=number(m.get(k)); v=n/100 if n is not None else None
    return v if v is not None and 0<=v<=1 else None

def cents(v): return '—' if v is None else f'{100*v:.1f}¢'

def fresh(t,now,limit=30):
    age=(now-pd.Timestamp(t)).total_seconds(); return -5<=age<=limit

@st.cache_data(ttl=12,show_spinner=False)
def market(series):
    rows=get(K+'/markets',{'series_ticker':series,'status':'open','limit':100}).get('markets',[])
    now=pd.Timestamp.now(tz='UTC')
    active=[m for m in rows if pd.Timestamp(m['open_time'])<=now<pd.Timestamp(m['close_time'])]
    if len(active)!=1: raise ValueError('Expected exactly one active contract; found '+str(len(active)))
    return active[0],now

@st.cache_data(ttl=8,show_spinner=False)
def ticker(coin):
    d=get(C+'/products/'+coin+'-USD/ticker'); p=number(d.get('price')); t=pd.Timestamp(d['time'])
    if p is None or p<=0: raise ValueError('Invalid exchange price')
    return p,t

@st.cache_data(ttl=45,show_spinner=False)
def candles(coin):
    rows=get(C+'/products/'+coin+'-USD/candles',{'granularity':60})
    d=pd.DataFrame(rows,columns=['time','low','high','open','close','volume']); d['time']=pd.to_datetime(d.time,unit='s',utc=True)
    return d.sort_values('time').drop_duplicates('time')

st.title('◈ ORACLE V2')
coin=st.selectbox('Crypto · 15 minute',list(COINS))
advanced=st.checkbox('Advanced research indicators',False)
st.caption('Paper research only · Exchange proxy is not the official settlement index')

@st.fragment(run_every=15)
def terminal():
    errors=[]; m=None; p=None; target=None; d=None
    try: m,received=market(COINS[coin])
    except Exception as e: errors.append('Kalshi: '+str(e))
    try: p,t=ticker(coin)
    except Exception as e: errors.append('Exchange quote: '+str(e))
    try: d=candles(coin)
    except Exception as e: errors.append('Chart history: '+str(e))
    now=pd.Timestamp.now(tz='UTC')
    if m is not None:
        end=pd.Timestamp(m['close_time']); start=pd.Timestamp(m['open_time']); left=max(0,int((end-now).total_seconds()))
        if not start<=now<end or not fresh(received,now,30): errors.append('Contract snapshot expired')
        st.markdown(f'## {left//60:02d}:{left%60:02d} remaining'); st.caption(m.get('title','')); st.caption(m.get('ticker',''))
        target=number(m.get('floor_strike'))
        if target is None or target<=0: target=None; errors.append('Contract target unavailable')
        a,b=st.columns(2)
        for col,side,label in [(a,'yes','UP / YES'),(b,'no','DOWN / NO')]:
            ask=quote(m,side+'_ask'); bid=quote(m,side+'_bid'); col.metric(label+' ask',cents(ask)); col.caption('Exit bid '+cents(bid))
            if ask is None or bid is None or ask<bid: errors.append(label+' quote unavailable or invalid')
    else: st.subheader('No verified active contract')
    live=p is not None and fresh(t,now)
    if p is not None and not live: errors.append('Exchange trade timestamp is stale')
    if live:
        st.metric('Latest exchange trade',f'${p:,.4f}' if p<10 else f'${p:,.2f}',f'{p-target:+,.4f} vs target' if target is not None else None)
        st.caption(f'Exchange trade age: {max(0,(now-t).total_seconds()):.0f}s')
    else: st.metric('Live exchange price','Unavailable')
    if target is not None: st.write(f'**Contract target: ${target:,.4f}**')
    if d is not None and not d.empty:
        view=d[d.time>=start].copy() if m is not None else d.tail(15).copy()
        view=view[view.time<=now]
        fig=go.Figure(); fig.add_scatter(x=view.time,y=view.close,mode='lines',name='Minute history',line=dict(color='#a78bfa',width=3))
        if live: fig.add_scatter(x=[t],y=[p],mode='markers',name='Latest trade',marker=dict(color='#a78bfa',size=9))
        if target is not None:
            fig.add_hline(y=target,line_dash='dash',line_color='#eab308',annotation_text='Target')
            vals=list(view.close)+[target]+([p] if live else []); lo=min(vals); hi=max(vals); pad=max((hi-lo)*.15,abs(target)*.0001)
            fig.add_hrect(y0=target,y1=hi+pad,fillcolor='green',opacity=.09,line_width=0); fig.add_hrect(y0=lo-pad,y1=target,fillcolor='red',opacity=.09,line_width=0)
        if advanced:
            for n in [9,21]: fig.add_scatter(x=view.time,y=d.close.ewm(span=n,adjust=False).mean().reindex(view.index),name=f'EMA {n}',mode='lines')
        fig.update_layout(template='plotly_dark',height=340,margin=dict(l=5,r=5,t=15,b=10),showlegend=advanced,xaxis_title='UTC')
        if m is not None: fig.update_xaxes(range=[start,end])
        st.plotly_chart(fig,use_container_width=True,config={'displayModeBar':False})
        if (now-d.time.iloc[-1]).total_seconds()>150: errors.append('Historical candles are stale')
    for error in errors: st.warning(error)
    st.subheader('ORACLE DECISION: WAIT')
    st.caption('Data checks failed.' if errors else 'Feed checks passed; independent forecast and settlement model not validated.')
    st.caption('No entry or exit recommendation. Market asks are prices, not calibrated forecasts.')
    with st.expander('System diagnostics'):
        st.write('Refresh interval: 15 seconds while page is active. HTTP failures are retried once for server errors; rate limits wait until the next refresh.')
        st.write('Kalshi series:',COINS[coin]); st.write('Checked UTC:',str(now)); st.write('Issues:',errors or ['No detected feed errors'])
        st.write('Series availability, settlement rules and live deployment require verification. No background journal or trading is implemented.')
terminal()
