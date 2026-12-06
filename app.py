import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timezone

st.set_page_config(page_title='Oracle V3', page_icon='◈', layout='wide')
st.markdown('''<style>.stApp{background:#0b1018;color:#e2e8f0}.block-container{padding-top:1.5rem;max-width:1000px}[data-testid="stMetric"]{background:#141e2b;padding:8px;border-radius:12px}</style>''',unsafe_allow_html=True)
BASE='https://api.elections.kalshi.com/trade-api/v2'
COINS={'BTC':'KXBTC15M','ETH':'KXETH15M','SOL':'KXSOL15M','XRP':'KXXRP15M','DOGE':'KXDOGE15M','BNB':'KXBNB15M','HYPE':'KXHYPE15M'}
@st.cache_data(ttl=10)
def get(path,params=None):
    r=requests.get(BASE+path,params=params,timeout=6);r.raise_for_status();return r.json()
@st.cache_data(ttl=30)
def candles(coin):
    r=requests.get(f'https://api.exchange.coinbase.com/products/{coin}-USD/candles',params={'granularity':60},timeout=6);r.raise_for_status()
    d=pd.DataFrame(r.json(),columns=['time','low','high','open','close','volume']);d['time']=pd.to_datetime(d.time,unit='s',utc=True);return d.sort_values('time')
@st.cache_data(ttl=10)
def spot(coin):
    r=requests.get(f'https://api.exchange.coinbase.com/products/{coin}-USD/ticker',timeout=6);r.raise_for_status();j=r.json();return float(j['price']),pd.Timestamp(j['time'])
def quote(m,k):
    try:
        v=m.get(k+'_dollars');return float(v) if v is not None else float(m[k])/100
    except (ValueError,TypeError,KeyError):return None
def cents(v):return '—' if v is None else f'{v*100:.0f}¢'
def remember(key,fn):
    try:
        value=fn();st.session_state[key]=value;return value,True
    except Exception:return st.session_state.get(key),False
st.title('◈ ORACLE V3')
coin=st.selectbox('Crypto · 15M',list(COINS))
span=st.radio('Range',['Contract','15M','1H','4H'],horizontal=True)
ema=st.checkbox('EMA 9 / 21')
@st.fragment(run_every=10)
def terminal():
    now=pd.Timestamp(datetime.now(timezone.utc))
    def active():
        ms=get('/markets',{'series_ticker':COINS[coin],'status':'open','limit':100}).get('markets',[])
        return min((m for m in ms if pd.Timestamp(m['open_time'])<=now<pd.Timestamp(m['close_time'])),key=lambda m:m['close_time'],default=None)
    m,market_ok=remember('market_'+coin,active)
    if m and not(pd.Timestamp(m['open_time'])<=now<pd.Timestamp(m['close_time'])):m=None
    left=max(0,int((pd.Timestamp(m['close_time'])-now).total_seconds())) if m else None
    st.subheader(f'{left//60:02d}:{left%60:02d} remaining' if left is not None else 'No active contract')
    st.caption('Market feed responding' if market_ok else 'STALE market feed — cached quotes only')
    m=m or {};a,b=st.columns(2);a.metric('UP ask',cents(quote(m,'yes_ask')));b.metric('DOWN ask',cents(quote(m,'no_ask')))
    try:target=float(m['floor_strike'])
    except (KeyError,ValueError,TypeError):target=None
    d,history_ok=remember('history_'+coin,lambda:candles(coin))
    p,spot_ok=remember('spot_'+coin,lambda:spot(coin))
    fresh=bool(p and spot_ok and 0<=(now-p[1]).total_seconds()<=45)
    if p:st.metric('Exchange proxy price',f'${p[0]:,.4f}',f'{p[0]-target:+,.4f} vs target' if target is not None else None)
    if not fresh:st.warning('Spot feed stale or unavailable — do not act on cached prices.')
    if not history_ok:st.warning('Historical feed unavailable — showing last saved candles if present.')
    if d is not None and not d.empty:
        d=d.copy();d['ema9']=d.close.ewm(span=9,adjust=False).mean();d['ema21']=d.close.ewm(span=21,adjust=False).mean()
        v=d[d.time>=pd.Timestamp(m['open_time'])] if span=='Contract' and m else d.tail({'Contract':15,'15M':15,'1H':60,'4H':240}[span])
        fig=go.Figure();fig.add_scatter(x=v.time,y=v.close,name='Exchange proxy',line=dict(color='#60a5fa'))
        if p and fresh:fig.add_scatter(x=[p[1]],y=[p[0]],mode='markers',name='Latest trade',marker=dict(color='#34d399',size=9))
        if ema:
            for k in ['ema9','ema21']:fig.add_scatter(x=v.time,y=v[k],name=k)
        if target is not None:fig.add_hline(y=target,line_dash='dash',line_color='#fbbf24',annotation_text='Target')
        if span=='Contract' and m:fig.update_xaxes(range=[m['open_time'],m['close_time']])
        fig.update_layout(template='plotly_dark',height=320,margin=dict(l=5,r=5,t=10,b=10),paper_bgcolor='#0b1018',plot_bgcolor='#0b1018',legend=dict(orientation='h'))
        st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False})
    st.subheader('Oracle decision: WAIT')
    st.caption('Paper research only. Coinbase is not the official settlement index. No calibrated edge established.')
    with st.expander('Research and diagnostics'):
        st.write({'ticker':m.get('ticker'),'market_feed_ok':market_ok,'history_feed_ok':history_ok,'spot_fresh':fresh,'target':target,'seconds_remaining':left,'up_bid':quote(m,'yes_bid'),'down_bid':quote(m,'no_bid')})
        st.write('7:28 checkpoint: 448 seconds remaining. Existing background research files are unchanged.')
    with st.expander('Order book and trades'):
        if m and market_ok:
            try:st.json(get('/markets/'+m['ticker']+'/orderbook',{'depth':10}),expanded=False)
            except Exception:st.warning('Order book unavailable')
            try:st.dataframe(get('/markets/trades',{'ticker':m['ticker'],'limit':20}).get('trades',[]))
            except Exception:st.warning('Trades unavailable')
terminal()
