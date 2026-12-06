import streamlit as st
import pandas as pd
from pathlib import Path
from trading_engine import scan
st.set_page_config(page_title='Oracle',layout='wide')
st.title('ORACLE | Market Intelligence')
st.caption('Paper research only • No orders • No paid API required')
a,b,c=st.tabs(['Market scanner','Oracle 15 journal','System health'])
with a:
    pages=st.slider('Pages to scan (up to 200 markets each)',1,10,3)
    if st.button('Scan Kalshi markets',type='primary'):
        try:
            with st.spinner('Fetching public markets…'):
                st.session_state['markets']=scan(pages)
            st.session_state.pop('error',None)
        except Exception as e:
            st.session_state.pop('markets',None); st.session_state['error']=str(e)
    if 'error' in st.session_state: st.error(st.session_state['error'])
    df=st.session_state.get('markets')
    if df is not None and not df.empty:
        st.metric('Markets scanned',len(df))
        q=st.text_input('Search markets')
        view=df[df['Market'].fillna('').str.contains(q,case=False,regex=False)]
        st.dataframe(view.sort_values('Volume',ascending=False),use_container_width=True,hide_index=True)
        st.download_button('Export snapshot',df.to_csv(index=False),'oracle_markets.csv')
    elif df is not None: st.info('No open markets returned.')
    st.info('WAIT is mandatory until an independent probability model is validated. Market prices alone do not establish an edge.')
with b:
    p=Path('oracle15_cloud_journal.csv')
    if p.exists():
        try:
            j=pd.read_csv(p); st.metric('Recorded observations',len(j)); st.dataframe(j,use_container_width=True); st.download_button('Export journal',p.read_bytes(),p.name)
        except Exception as e: st.error(str(e))
    else: st.warning('Journal not found.')
with c:
    for name in ['oracle15.py','oracle15_worker.py','oracle15.sqlite3','oracle15_cloud_journal.csv','.github/workflows']:
        st.write(('Present: ' if Path(name).exists() else 'Missing: ')+name)
    st.caption('File presence does not verify worker execution or model accuracy.')
