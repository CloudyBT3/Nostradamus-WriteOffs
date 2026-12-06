import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
from integrity import kraken, inspect, number
st.set_page_config(page_title='Oracle V3.1',layout='wide')
BASE='https://api.elections.kalshi.com/trade-api/v2'
COINS={'BTC':'KXBTC15M','ETH':'KXETH15M','SOL':'KXSOL15M','XRP':'KXXRP15M','DOGE':'KXDOGE15M','BNB':'KXBNB15M','HYPE':'KXHYPE15M'}
def get(url,params=None):
    r=requests.get(url,params=params,timeout=6);r.raise_for_status();return r.json()
@st.cache_data(ttl=8)
def market(coin):
    return get(BASE+'/markets',{'series_ticker':COINS[coin],'status':'open','limit':100}),pd.Timestamp.now(tz='UTC')
@st.cache_data(ttl=8)
def spot(coin):
    j=get(f'https://api.exchange.coinbase.com/products/{coin}-USD/ticker');return float(j['price']),pd.Timestamp(j['time'])
@st.cache_data(ttl=15)
def reference(coin): return kraken(coin)
@st.cache_data(ttl=30)
def candles(coin):
    d=pd.DataFrame(get(f'https://api.exchange.coinbase.com/products/{coin}-USD/candles',{'granularity':60}),columns=['time','low','high','open','close','volume']);d['time']=pd.to_datetime(d.time,unit='s',utc=True);return d.sort_values('time')
def quote(m,k):
    v=number(m.get(k+'_dollars')); old=number(m.get(k));return v if v is not None else old/100 if old is not None else None
def cents(x):return '—' if x is None else f'{x*100:.1f}¢'
st.title('◈ ORACLE V3.1')
coin=st.selectbox('Crypto · 15M',list(COINS)); span=st.radio('Chart range',['Contract','15M','1H','4H'],horizontal=True); ema=st.checkbox('Show EMA 9 / 21')
@st.fragment(run_every=10)
def terminal():
    errors={}
    def attempt(name,fn):
        try:return fn()
        except Exception as e:errors[name]=str(e);return None
    data=attempt('Kalshi',lambda:market(coin));p=attempt('Coinbase',lambda:spot(coin));ref=attempt('Kraken',lambda:reference(coin));d=attempt('Candles',lambda:candles(coin))
    now=pd.Timestamp.now(tz='UTC');m={}
    if data:
        def select():return min((x for x in data[0].get('markets',[]) if pd.Timestamp(x['open_time'])<=now<pd.Timestamp(x['close_time'])),key=lambda x:x['close_time'],default={})
        m=attempt('Contract selection',select) or {}
    left=max(0,int((pd.Timestamp(m['close_time'])-now).total_seconds())) if m else None
    st.subheader(f'{left//60:02d}:{left%60:02d} remaining' if left is not None else 'No active contract')
    st.caption(m.get('ticker','No ticker'))
    a,b=st.columns(2);a.metric('UP ask',cents(quote(m,'yes_ask')));b.metric('DOWN ask',cents(quote(m,'no_ask')));a.caption('Bid '+cents(quote(m,'yes_bid')));b.caption('Bid '+cents(quote(m,'no_bid')))
    target=number(m.get('floor_strike'));age=(now-p[1]).total_seconds() if p else None;fresh=age is not None and 0<=age<=45
    fmt=lambda x:f'${x:,.2f}' if x is not None else '—'
    a,b=st.columns(2);a.metric('Coinbase proxy',fmt(p[0] if p else None));b.metric('Kraken comparison',fmt(ref));st.caption(f'Target: {fmt(target)} · Coinbase trade age: {age:.1f}s' if age is not None else f'Target: {fmt(target)} · Trade age unknown')
    if p and target is not None:st.caption(f'Distance from target: {p[0]-target:+,.2f}')
    if p and ref:st.caption(f'Exchange difference: {abs(p[0]-ref)/ref:.3%}')
    issues=inspect(m,p,ref,bool(data),fresh,d is not None,target,quote)
    st.error('Oracle decision: WAIT')
    with st.expander('Why WAIT?',expanded=True):
        for issue in issues:st.write('• '+issue)
        for name,error in errors.items():st.caption(f'{name}: {error}')
    if d is not None and not d.empty:
        d=d.copy();d['EMA 9']=d.close.ewm(span=9,adjust=False).mean();d['EMA 21']=d.close.ewm(span=21,adjust=False).mean();v=d[d.time>=pd.Timestamp(m['open_time'])] if span=='Contract' and m else d.tail({'Contract':15,'15M':15,'1H':60,'4H':240}[span]);fig=go.Figure();fig.add_scatter(x=v.time,y=v.close,name='Coinbase close',line=dict(color='#60a5fa'))
        if ema:
            for k in ['EMA 9','EMA 21']:fig.add_scatter(x=v.time,y=v[k],name=k)
        if p and fresh:fig.add_scatter(x=[p[1]],y=[p[0]],mode='markers',name='Latest trade')
        if target is not None:fig.add_hline(y=target,line_dash='dash',line_color='#fbbf24',annotation_text='Target')
        if span=='Contract' and m:fig.update_xaxes(range=[m['open_time'],m['close_time']])
        fig.update_layout(template='plotly_dark',height=350,margin=dict(l=5,r=5,t=10,b=5),legend=dict(orientation='h',y=-.25),yaxis_tickformat=',.2f',xaxis_title='UTC');st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False})
    with st.expander('Research and diagnostics'):
        st.write({'ticker':m.get('ticker'),'response_age_seconds':(now-data[1]).total_seconds() if data else None,'quote_age':'unknown','rules_primary':m.get('rules_primary'),'rules_secondary':m.get('rules_secondary'),'seconds_remaining':left,'paper_only':True});st.caption('7:28 checkpoint = 448 seconds remaining.')
    with st.expander('Order book and trades'):
        if m:
            if st.checkbox('Load order book and trades',key='book'):
                for path,params in [('/markets/'+m['ticker']+'/orderbook',{'depth':10}),('/markets/trades',{'ticker':m['ticker'],'limit':20})]:
                    result=attempt(path,lambda:get(BASE+path,params));st.json(result,expanded=False) if result else st.warning('Unavailable')
terminal()
