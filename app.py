import streamlit as st
import pandas as pd
from pathlib import Path
from trading_engine import scan
from validation import load,metrics
st.set_page_config(page_title='Oracle',layout='wide')
st.title('ORACLE | Market Intelligence')
st.caption('Paper research only • No orders • No paid API required')
@st.cache_data(ttl=120,show_spinner=False)
def cached_scan(pages): return scan(pages)
a,b,c,d=st.tabs(['Market scanner','Oracle 15 journal','System health','Validation Lab'])
with a:
    pages=st.slider('Pages to scan (up to 200 markets each)',1,10,2)
    if st.button('Scan Kalshi markets',type='primary'):
        try:
            with st.spinner('Fetching public markets…'): st.session_state['markets']=cached_scan(pages)
            st.session_state.pop('error',None)
        except Exception as e: st.session_state['error']=str(e)
    if 'error' in st.session_state: st.error(st.session_state['error']); st.warning('Any displayed snapshot may be stale.')
    df=st.session_state.get('markets')
    if df is not None:
        st.metric('Usable markets',len(df)); st.write('Scan diagnostics',df.attrs)
        if df.attrs.get('warning'): st.warning('Partial scan: '+df.attrs['warning'])
        if not df.empty:
            q=st.text_input('Search markets'); view=df[df['Market'].fillna('').str.contains(q,case=False,regex=False)]
            st.dataframe(view.sort_values('Volume',ascending=False),use_container_width=True,hide_index=True)
            st.download_button('Export snapshot',df.to_csv(index=False),'oracle_markets.csv')
        else: st.info('No markets passed the data quality filters.')
    st.info('WAIT is mandatory until an independent probability model is validated.')
with b:
    p=Path('oracle15_cloud_journal.csv')
    if p.exists():
        try:
            j=pd.read_csv(p); st.metric('Recorded observations',len(j)); st.dataframe(j,use_container_width=True); st.download_button('Export journal',p.read_bytes(),p.name)
        except Exception as e: st.error(str(e))
    else: st.warning('Journal not found.')
with c:
    for name in ['oracle15.py','oracle15_worker.py','oracle15.sqlite3','oracle15_cloud_journal.csv','.github/workflows','validation.py','validation_worker.py','validation_journal.csv']:
        st.write(('Present: ' if Path(name).exists() else 'Missing: ')+name)
    st.caption('File presence does not verify worker execution or model accuracy.')
with d:
    st.subheader('Market benchmark — not an independent model')
    try:
        j=load(); m=metrics(j); x,y,z=st.columns(3)
        x.metric('Observations',len(j)); y.metric('Settled',m['settled']); z.metric('Benchmark accuracy','—' if m['accuracy'] is None else f"{m['accuracy']:.1%}")
        st.write('Brier score (lower is better):',m['brier']); st.write('Independent model: not validated. Net return: not measured.')
        st.dataframe(j,use_container_width=True); st.download_button('Export validation journal',j.to_csv(index=False),'validation_journal.csv')
    except Exception as e: st.error(str(e))
    st.warning('Clearance: WAIT. Market midpoint is a benchmark, not a proven edge.')
