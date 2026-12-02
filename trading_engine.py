"""Paper-only breakout/retest research. No order execution."""
import numpy as np
import pandas as pd

ASSETS={'BTC':'BTC-USD','ETH':'ETH-USD','SOL':'SOL-USD','GBP/JPY':'GBPJPY=X'}

def prepare(raw, now=None):
    x=raw.copy()
    if isinstance(x.columns,pd.MultiIndex): x.columns=x.columns.get_level_values(0)
    x=x[['Open','High','Low','Close','Volume']].dropna().sort_index()
    x.index=pd.to_datetime(x.index,utc=True)
    x=x[~x.index.duplicated(keep='last')]
    now=pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    x=x[x.index+pd.Timedelta(minutes=15)<=now].copy()
    c=x.Close; d=c.diff(); prev=c.shift()
    x['atr']=pd.concat([x.High-x.Low,(x.High-prev).abs(),(x.Low-prev).abs()],axis=1).max(axis=1).rolling(14).mean()
    gain=d.clip(lower=0).rolling(14).mean(); loss=(-d.clip(upper=0)).rolling(14).mean()
    x['rsi']=100-100/(1+gain/loss.replace(0,np.nan)); x.loc[(loss==0)&(gain>0),'rsi']=100
    x['upper']=x.High.shift().rolling(20).max(); x['lower']=x.Low.shift().rolling(20).min()
    x['ceiling']=x.High.shift().rolling(96).max(); x['floor']=x.Low.shift().rolling(96).min()
    x['volratio']=x.Volume/x.Volume.shift().rolling(20).mean().replace(0,np.nan)
    h=x.Close.resample('1h',label='right',closed='left').agg(['last','count']); h=h[h['count']==4]
    h['fast']=h['last'].ewm(span=20,min_periods=20,adjust=False).mean(); h['slow']=h['last'].ewm(span=50,min_periods=50,adjust=False).mean()
    end=x.index+pd.Timedelta(minutes=15)
    for k in ['fast','slow']: x[k]=h[k].reindex(end,method='ffill').to_numpy()
    x['hour_age']=(end-h.index.to_series().reindex(end,method='ffill').array).total_seconds()
    x['ema15fast']=c.ewm(span=20,adjust=False).mean()
    x['ema15slow']=c.ewm(span=50,adjust=False).mean()
    up=x.High.diff(); down=-x.Low.diff()
    tr=pd.concat([x.High-x.Low,(x.High-prev).abs(),(x.Low-prev).abs()],axis=1).max(axis=1)
    smooth=lambda v:v.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    plus=100*smooth(up.where((up>down)&(up>0),0))/smooth(tr)
    minus=100*smooth(down.where((down>up)&(down>0),0))/smooth(tr)
    x['adx']=smooth(100*(plus-minus).abs()/(plus+minus).replace(0,np.nan))
    return x

def evaluate_v1(x,i,forex=False):
    r=x.iloc[i]; p=x.iloc[i-1]; a=r.atr; c=r.Close
    if not np.isfinite([a,r.fast,r.slow,r.rsi,r.upper,r.lower,r.ceiling,r.floor,r.hour_age]).all() or a<=0 or r.hour_age>3600: return {'side':'WAIT','score':0,'reason':'Insufficient fresh indicator history'}
    candidates=[]
    for s in (1,-1):
        level=r.upper if s==1 else r.lower
        breakout=s*(c-level)>0 and s*(p.Close-level)<=0
        old=p.upper if s==1 else p.lower
        retest=s*(p.Close-old)>0 and abs((r.Low if s==1 else r.High)-old)<=.35*a and s*(c-old)>0
        entry=c; stop=c-s*1.25*a; target=c+s*2.5*a
        clearance=(r.ceiling-c if s==1 else c-r.floor)
        checks={'Hourly trend':s*(r.fast-r.slow)>0,'Breakout or retest':breakout or retest,'Momentum':(55<=r.rsi<=75 if s==1 else 25<=r.rsi<=45),'Target clearance':clearance>=2.5*a,'Volatility':.0003<=a/c<=.025,'Volume':forex or (np.isfinite(r.volratio) and r.volratio>=1.1)}
        score=round(100*sum(checks.values())/len(checks)); candidates.append(dict(side=('BUY' if s==1 else 'SELL') if all(checks.values()) else 'WAIT',score=score,entry=entry,stop=stop,target=target,reason='; '.join(k for k,v in checks.items() if not v),checks=checks,direction=s))
    return max(candidates,key=lambda z:(z['side']!='WAIT',z['score']))

def evaluate(x,i,forex=False,cost=.001):
    r=x.iloc[i]; a=r.atr; c=r.Close
    if i<205 or not np.isfinite([a,c,r.fast,r.slow,r.rsi,r.adx,r.hour_age]).all() or a<=0 or c<=0 or r.hour_age>3600:
        return dict(side='WAIT',score=0,reason='Insufficient fresh indicator history',checks={})
    candidates=[]
    for direction in (1,-1):
        d=direction; retest=False; volume=False
        for j in range(i-4,i):
            b=x.iloc[j]; level=b.upper if d==1 else b.lower
            if x.index[i]-x.index[j]!=pd.Timedelta(minutes=15*(i-j)): continue
            if d*(b.Close-level)<=.1*b.atr or d*(x.Close.iloc[j-1]-level)>0: continue
            if (d*(x.Close.iloc[j+1:i+1]-level)<-.25*a).any(): continue
            touch=r.Low if d==1 else r.High
            if abs(touch-level)<=.35*a and d*(c-level)>.1*a and d*(c-r.Open)>0:
                retest=True; volume=forex or b.volratio>=1.2; break
        risk=1.75*a; boundary=r.ceiling if d==1 else r.floor
        checks={'Hourly and 15m trend':d*(r.fast-r.slow)>0 and d*(r.ema15fast-r.ema15slow)>0,
                'Confirmed breakout and retest':retest,'Momentum':55<=r.rsi<=70 if d==1 else 30<=r.rsi<=45,
                'Trend strength ADX':r.adx>=25,'Breakout volume / FX exemption':volume,
                'Volatility':.0003<=a/c<=.025,'Target clearance':d*(boundary-c)>=2*risk,
                'Cost protection':cost*c/risk<=.20}
        checks={k:bool(v) for k,v in checks.items()}
        candidates.append(dict(side=('BUY' if d==1 else 'SELL') if all(checks.values()) else 'WAIT',score=round(100*sum(checks.values())/len(checks)),entry=c,stop=c-d*risk,target=c+d*2*risk,boundary=boundary,direction=d,checks=checks,reason='; '.join(k for k,v in checks.items() if not v)))
    return max(candidates,key=lambda q:(q['side']!='WAIT',q['score']))

def replay(x,forex=False,cost=.001,version=2):
    rows=[]; i=200; daily={}
    while i<len(x)-1:
        q=(evaluate_v1(x,i,forex) if version==1 else evaluate(x,i,forex,cost)); day=x.index[i].date()
        if q['side']=='WAIT' or daily.get(day,0)>=3: i+=1; continue
        j=i+1; entry=x.Open.iloc[j]; s=q['direction']; risk=abs(q['entry']-q['stop']); stop=entry-s*risk; target=entry+s*2*risk
        if abs(entry-q['entry'])>.25*risk or x.index[j]-x.index[i]!=pd.Timedelta(minutes=15): i+=1; continue
        if version==2 and (cost*entry/risk>.20 or s*(q["boundary"]-target)<0): i+=1; continue
        daily[day]=daily.get(day,0)+1; exit_price=None; outcome='timeout'
        for k in range(j,min(j+16,len(x))):
            r=x.iloc[k]; hit_stop=r.Low<=stop if s==1 else r.High>=stop; hit_target=r.High>=target if s==1 else r.Low<=target
            if hit_stop: exit_price=min(stop,r.Open) if s==1 else max(stop,r.Open); outcome='stop'; break
            if hit_target: exit_price=target; outcome='target'; break
        if exit_price is None:
            if k==len(x)-1 and k<j+15: break
            exit_price=x.Close.iloc[k]
        net=(s*(exit_price-entry)-cost*entry)/risk
        rows.append(dict(signal_time=x.index[i],entry_time=x.index[j],exit_time=x.index[k],side=q['side'],entry=entry,stop=stop,target=target,exit=exit_price,outcome=outcome,net_R=net)); i=k+1
    return pd.DataFrame(rows)

def show():
    import streamlit as st
    import yfinance as yf
    st.header('Trading Intelligence V2'); st.caption('Paper research only • 15-minute entries / hourly trend • no orders')
    @st.cache_data(ttl=120,show_spinner=False)
    def load(symbol): return yf.download(symbol,period='60d',interval='15m',progress=False,auto_adjust=False,threads=False)
    selected=st.multiselect('Assets',list(ASSETS),default=list(ASSETS),key='ti_assets')
    cost=st.number_input('Estimated round-trip cost (%)',0.0,2.0,0.10,0.01,key='ti_cost')/100
    if st.button('Refresh / scan',key='ti_scan'): load.clear()
    results=[]
    for name in selected:
        try:
            x=prepare(load(ASSETS[name])); q=evaluate(x,len(x)-1,name=='GBP/JPY',cost)
            if pd.Timestamp.now(tz='UTC')-(x.index[-1]+pd.Timedelta(minutes=15))>pd.Timedelta(minutes=20): q.update(side='WAIT',reason='Stale or closed market')
            results.append((name,x,q))
        except Exception as e: st.warning(f'{name}: data unavailable ({type(e).__name__})')
    for name,x,q in sorted(results,key=lambda z:(z[2]['side']!='WAIT',z[2]['score']),reverse=True):
        with st.container(border=True):
            st.subheader(f"{name} — {q['side']}"); st.caption(f"Rule alignment: {q['score']}/100 (not win probability) • {x.index[-1]+pd.Timedelta(minutes=15)}")
            if q['side']!='WAIT':
                for col,key in zip(st.columns(3),['entry','stop','target']): col.metric(key.title(),f"{q[key]:,.4f}")
                st.caption('Indicative entry only; 2:1 gross reward/risk; next candle execution may differ.')
            else: st.write(q['reason'])
            for rule, passed in q.get('checks',{}).items(): st.write(('PASS — ' if passed else 'WAIT — ')+rule)
            st.line_chart(x[['Close']].tail(96))
            with st.expander('Historical paper replay'):
                for version in (1,2):
                    trades=replay(x,name=='GBP/JPY',cost,version)
                    st.markdown(f"**V{version} — historical comparison**")
                    if trades.empty: st.info('No completed qualifying trades.'); continue
                    r=trades.net_R; equity=pd.concat([pd.Series([0.]),r.reset_index(drop=True)],ignore_index=True).cumsum()
                    losses=-r[r<0].sum(); pf=r[r>0].sum()/losses if losses else float('inf')
                    st.write(f"{len(r)} trades • {(r>0).mean():.1%} net winners • {r.sum():.2f} net R • {r.mean():.2f} R/trade • PF {pf:.2f} • max drawdown {(equity.cummax()-equity).max():.2f} R")
                    st.dataframe(trades,hide_index=True)
                    st.download_button(f'Export V{version} replay',trades.to_csv(index=False),f'{name.replace("/", "")}_V{version}_replay.csv',key=f'ti_export_{name}_{version}')
                st.caption('Same available historical data and costs. This is not independent validation. Freeze settings and test on later unseen candles.')
    st.caption('Replay uses next candle open, stop-first on ambiguous candles, 16-bar timeout and estimated costs. No live forward journal yet. FX volume is unavailable and not required. Yahoo data can be delayed; results are not Kalshi contract probabilities.')
