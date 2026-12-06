import streamlit as st
import requests, pandas as pd, numpy as np, plotly.graph_objects as go
from datetime import datetime, timezone
st.set_page_config(page_title='Oracle',page_icon='◈',layout='wide')
st.markdown('''<style>.stApp{background:#0b1018;color:#e2e8f0} [data-testid="stMetric"]{background:#141e2b;padding:12px;border-radius:12px} .block-container{padding-top:2rem;max-width:1200px}</style>''',unsafe_allow_html=True)
BASE='https://api.elections.kalshi.com/trade-api/v2'
COINS={'BTC':'KXBTC15M','ETH':'KXETH15M','SOL':'KXSOL15M','XRP':'KXXRP15M','DOGE':'KXDOGE15M','BNB':'KXBNB15M','HYPE':'KXHYPE15M'}
@st.cache_data(ttl=5)
def get(path,params=None):
 r=requests.get(BASE+path,params=params,timeout=8);r.raise_for_status();return r.json()
@st.cache_data(ttl=15)
def candles(coin):
 r=requests.get(f'https://api.exchange.coinbase.com/products/{coin}-USD/candles',params={'granularity':60},timeout=8);r.raise_for_status()
 d=pd.DataFrame(r.json(),columns=['time','low','high','open','close','volume']);d['time']=pd.to_datetime(d.time,unit='s',utc=True);return d.sort_values('time')
def dollars(m,k):
 v=m.get(k+'_dollars');return float(v) if v is not None else float(m[k])/100 if m.get(k) is not None else None
def cents(v):return '—' if v is None else f'{v*100:.0f}¢'
st.title('◈ ORACLE')
coin=st.selectbox('Crypto · 15M',list(COINS),label_visibility='collapsed')
span=st.radio('Chart range',['FIXED','15M','1H','4H'],horizontal=True)
with st.expander('Advanced'):
 ema=st.checkbox('EMA 9 / 21'); boll=st.checkbox('Bollinger bands'); rsi=st.checkbox('RSI / MACD'); keep=st.checkbox('Keep target in view',True)
@st.fragment(run_every=5)
def terminal():
 now=datetime.now(timezone.utc);m=None
 try:
  markets=get('/markets',{'series_ticker':COINS[coin],'status':'open','limit':100}).get('markets',[])
  active=[x for x in markets if pd.Timestamp(x['open_time'])<=now<pd.Timestamp(x['close_time'])];m=min(active,key=lambda x:x['close_time']) if active else None
 except Exception as e:st.warning(f'Kalshi unavailable: {e}')
 if m:
  left=max(0,int((pd.Timestamp(m['close_time'])-now).total_seconds()));st.markdown(f'<h1 style="text-align:center;font-size:56px;margin:0">{left//60:02d}:{left%60:02d}</h1>',unsafe_allow_html=True);st.caption(m.get('title',''))
  a,b=st.columns(2);a.metric('UP ask',cents(dollars(m,'yes_ask')));b.metric('DOWN ask',cents(dollars(m,'no_ask')))
 else:st.warning('No verified active contract. Series identifier or availability may differ.');st.metric('Settlement countdown','—')
 target=m.get('floor_strike') if m else None
 try:target=float(target) if target is not None else None
 except (ValueError,TypeError):target=None
 st.caption('Price source: Coinbase one-minute candles — NOT the official CF Benchmarks index. No settlement average or calibrated forecast available.')
 try:
  d=candles(coin).copy();d['ema9']=d.close.ewm(span=9,adjust=False).mean();d['ema21']=d.close.ewm(span=21,adjust=False).mean();d['mid']=d.close.rolling(20).mean();d['sd']=d.close.rolling(20).std();delta=d.close.diff();gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean();loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean();d['rsi']=100-100/(1+gain/loss);d['macd']=d.close.ewm(span=12,adjust=False).mean()-d.close.ewm(span=26,adjust=False).mean();d['signal']=d.macd.ewm(span=9,adjust=False).mean()
  last=d.iloc[-1];age=(pd.Timestamp(now)-last.time).total_seconds();st.metric('Exchange candle price',f'${last.close:,.4f}',f'{last.close-target:+,.4f} vs target (proxy)' if target is not None else None)
  if age>120:st.error('STALE exchange data')
  view=d[d.time>=pd.Timestamp(m['open_time'])] if span=='FIXED' and m else d.tail({'FIXED':15,'15M':15,'1H':60,'4H':240}[span]);fig=go.Figure();fig.add_scatter(x=view.time,y=view.close,name='Exchange proxy',line=dict(color='#a78bfa'))
  if ema:
   for k in ['ema9','ema21']:fig.add_scatter(x=view.time,y=view[k],name=k)
  if boll:
   for sign in [-1,1]:fig.add_scatter(x=view.time,y=view.mid+sign*2*view.sd,name='Bollinger',line=dict(color='#64748b'))
  if target is not None:
   fig.add_hline(y=target,line_dash='dash',line_color='#fbbf24',annotation_text='Contract target')
   if keep and len(view):
    lo=min(view.close.min(),target);hi=max(view.close.max(),target);pad=max((hi-lo)*.1,abs(hi)*.00001);fig.update_yaxes(range=[lo-pad,hi+pad])
  fig.update_layout(template='plotly_dark',paper_bgcolor='#0b1018',plot_bgcolor='#0b1018',height=420,margin=dict(l=5,r=5,t=10,b=10),legend=dict(orientation='h'));st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False,'scrollZoom':True})
  if rsi:
   st.line_chart(view.set_index('time')[['rsi']]);st.line_chart(view.set_index('time')[['macd','signal']])
 except Exception as e:st.warning(f'Exchange chart unavailable: {e}')
 st.subheader('Oracle decision: WAIT');st.caption('Official index and validated model unavailable. Flip needs and forecast disabled rather than fabricated.')
 tab1,tab2,tab3=st.tabs(['Order book','Trades','Research'])
 if m:
  with tab1:
   try:
    book=get('/markets/'+m['ticker']+'/orderbook',{'depth':10});st.json(book,expanded=False)
   except Exception as e:st.warning(str(e))
  with tab2:
   try:st.dataframe(get('/markets/trades',{'ticker':m['ticker'],'limit':20}).get('trades',[]),use_container_width=True)
   except Exception as e:st.warning(str(e))
 with tab3:st.info('Paper-only. No automated orders, persistent journal or validated predictions in this release.')
terminal()
