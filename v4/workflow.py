"""Admin workflow for private archived batches and rolling price forecasts."""
import io, hashlib, uuid
import pandas as pd
import streamlit as st
from data_v4 import KINDS,KEY,release,normalize
from forecasting import (HIST,EXTRA,INITIAL,WFP,MODELS,RULES,prepare,read_source,
                         initial_release,panel_data,train,package)

TEMPLATES={
 HIST:'date,admin1,admin2,market,market_id,commodity,unit,priceflag,pricetype,currency,price,usdprice',
 'Verified USD':'Date,Region,District,Market,Commodity,Unit,PriceType,Price_USD',
 'Rainfall':'admin1,month,rainfall_mm,AvailableDate',
 'Conflict':'admin1,month,events,fatalities,AvailableDate',
 'World prices':'month,Feature,Value,AvailableDate',
 EXTRA:'Date,AvailableDate,Feature,Region,District,Market,Value'}
SOURCES=[HIST,*KINDS[:4],EXTRA]
def get_raw(asset,store):
    raw=store(asset['id'])
    if hashlib.sha256(raw).hexdigest()!=asset['digest']:
        raise ValueError('Stored data do not match the archive checksum.')
    return raw

@st.cache_data(show_spinner='Verifying the historical forecast archive…',max_entries=2)
def original(snapshot,_store):
    return initial_release([(a['kind'],get_raw(a,_store)) for a in snapshot])

def historical(assets,store):
    snapshot=[]
    for k,name in INITIAL.items():
        a=next((x for x in assets if x['kind']==k and x['name']==name),None)
        if not a:return None
        snapshot.append(a)
    return original(snapshot,store)

def snapshot_save(kind,filename,raw,df,api):
    admin,uid,store,table=api
    admin()
    digest=hashlib.sha256(raw).hexdigest()
    existing=table('assets','digest=eq.'+digest+'&select=id,kind')
    for e in existing:
        if e['kind']==kind or {e['kind'],kind}<={'Prices',HIST}:
            return e['id'],False
    ident=str(uuid.uuid4())
    store(ident,raw)
    if kind==KINDS[-1]:store(ident+'.csv',df.to_csv(index=False).encode())
    table('assets',payload=dict(id=ident,kind=kind,name=filename,rows=len(df),digest=digest,actor=uid))
    return ident,True

def intake(api):
    st.subheader('1 · Upload new observations')
    source=st.radio('Data format',list(TEMPLATES),horizontal=True,key='update_source')
    st.download_button('Download CSV template',TEMPLATES[source]+'\n',source.lower().replace(' ','_')+'.csv','text/csv')
    st.code(TEMPLATES[source],language=None)
    if source==HIST:
        st.write('Use original WFP monthly rows. Include Exchange rate observations in USD/LCU for each market, month and currency. The provider USD column may be empty.')
        st.caption('Use YYYY-MM-DD, numeric market IDs, SOS or SLS and units KG, L or Head. Actual and aggregate prices are eligible.')
    elif source=='Verified USD':
        st.caption('Use positive USD per KG, L or Head. Match the archived spelling of each market and commodity.')
    else:
        st.caption('Use YYYY-MM-DD and the actual release date. For other external series, keep one geographic scope per feature. Leave geographic columns blank for national data.')
    file=st.file_uploader('Choose a historical price CSV' if source in [HIST,'Verified USD'] else 'Choose an external CSV',type='csv',key='batch_'+source)
    if not file:
        st.caption('Select your CSV to preview it, then save the validated update.')
        return
    raw=file.getvalue()
    kind=HIST if source=='Verified USD' else source
    fmt,df=read_source(kind,raw)
    if source==HIST and fmt!='local':raise ValueError('Use the WFP template or choose Verified USD.')
    if source=='Verified USD' and (fmt!='usd' or df.attrs.get('issues') or not df.Unit.isin(['KG','L','Head']).all()):
        raise ValueError('Check blank or invalid dates, locations, units and USD prices. Use KG, L or Head.')
    if df.attrs.get('inferred_availability'):
        st.warning('Publication dates are missing. The first day of the next month will be assumed.')
    date=df['date'] if fmt=='local' else df['Date']
    st.write(f'{len(df):,} records · {date.min()} to {date.max()}')
    st.dataframe(df.head(12),hide_index=True)
    st.info('Originals are retained. For matching monthly keys the most recent selected file takes priority. Preprocess again and review a new release to change forecasts.')
    if st.button('Save historical update' if kind==HIST else 'Save external update',type='primary'):
        _,saved=snapshot_save(kind,file.name,raw,df,api)
        st.success('Archived. Continue to Preprocess.' if saved else 'Already archived. No duplicate saved.')

def charts(d):
    st.subheader('Historical price explorer')
    a,b,c=st.columns(3)
    item=a.selectbox('Commodity',sorted(d.Commodity.unique()),key='plotitem')
    z=d[d.Commodity==item]
    market=b.selectbox('Market',sorted(z.Market.unique()),key='plotmarket')
    z=z[z.Market==market]
    unit=c.selectbox('Unit',sorted(z.Unit.unique()),key='plotunit')
    z=z[z.Unit==unit].copy()
    z.Date=pd.to_datetime(z.Date)
    t1,t2,t3,t4=st.tabs(['Price trend','Price spread by unit','Seasonality','Records per year'])
    with t1:
        st.caption('Monthly median · USD per '+unit)
        st.line_chart(z.groupby('Date').Price_USD.median(),color='#008573')
    with t2:
        st.caption('All screened observations · USD per named unit')
        st.dataframe(d.groupby('Unit').Price_USD.describe().round(3))
    with t3:
        st.caption('Median price by calendar month for the selected series')
        st.bar_chart(z.groupby(z.Date.dt.month.rename('Month')).Price_USD.median())
    with t4:
        st.bar_chart(d.groupby(d.Date.str[:4].rename('Year')).size().rename('Records'))

def workspace(api,inventory,outlook):
    ss=st.session_state
    stage=st.radio('Pipeline',['Upload','Preprocess','Train & tune','Evaluation','Visualize','Forecast & publish'],horizontal=True,key='stage')
    if stage=='Upload':
        intake(api)
        return
    if stage=='Preprocess':
        st.subheader('2 · Prepare monthly training data')
        assets=[a for a in inventory() if a['kind'] in SOURCES]
        ids={a['id']:a for a in assets}
        label=lambda k:ids[k]['kind']+' · '+ids[k]['name']+' · '+ids[k]['created'][:16]
        selected=st.multiselect('Archived batches, oldest first',list(ids),default=list(ids),format_func=label)
        st.caption('WFP local prices use screened same-market monthly rates. FX ranges are 12,000–60,000 SOS and 5,000–15,000 SLS, with currency consistency checks. Standalone national exchange-rate files are excluded.')
        with st.expander('Screening and updates'):
            st.write('A matching rate must fall between half and twice the monthly currency median. Ambiguous SOS quotes in Borama, Burco and Hargeysa are excluded. Prices outside ¼–4 times the peer median are flagged for review. If fewer than five observations exist, the previous six observations supply the reference when at least three exist. These are screening assumptions and may flag real shocks.')
        if st.button('Preprocess data',type='primary',disabled=not selected):
            ss.pop('v4run',None);ss.pop('v4data',None)
            with st.spinner('Checking files and matching market-month exchange rates…'):
                use=[a for a in assets if a['id'] in selected]
                d,e,ledger=prepare([(a['kind'],get_raw(a,api[2])) for a in use])
                panel,nums=panel_data(d,e)
                ss.v4data=(d,e,ledger,panel,nums,{a['id']:a['digest'] for a in use})
    if 'v4data' not in ss:
        st.info('Select Preprocess and prepare your archived files first.')
        return
    d,e,ledger,panel,nums,inputs=ss.v4data
    st.caption(f'Prepared snapshot · {len(inputs)} files · {d.Date.min()} to {d.Date.max()}')
    if stage=='Preprocess':
        if set(selected)!=set(inputs):st.warning('Selection changed. Preprocess again to refresh this snapshot.')
        x,y,z=st.columns(3)
        x.metric('Eligible prices',f'{len(d):,}');y.metric('Markets',d.Market.nunique());z.metric('External series',e.Feature.nunique())
        st.dataframe(d.tail(10),hide_index=True)
        st.download_button('Download screened prices',d.to_csv(index=False),'prices.csv')
        if len(ledger):
            st.dataframe(ledger.reason.value_counts().rename('Rows'))
            st.download_button('Download screening audit',ledger.to_csv(index=False),'screening.csv')
        if len(e):
            st.dataframe(e.groupby('Feature').agg(Records=('Date','size'),Latest=('Date','max')))
            st.download_button('Download external inputs',e.to_csv(index=False),'external.csv')
        return
    if stage=='Visualize':
        charts(d)
        return
    if stage=='Train & tune':
        st.subheader('3 · Train and compare models')
        st.caption('Rules always included · '+', '.join(RULES))
        units=st.multiselect('Units',sorted(d.Unit.unique()),default=sorted(d.Unit.unique()))
        models=st.multiselect('ML candidates',MODELS,default=['Ridge residual','XGB residual'])
        st.subheader('Hyperparameter tuning and cross-validation')
        mode=st.radio('Training mode',['Fast · one setting','Tune · three settings'],horizontal=True)
        folds=st.slider('Expanding time folds',2,5,3)
        st.write('Each fold trains only on targets available by its forecast date. The lowest pooled validation MAE wins per unit and horizon. Later months calibrate the interval and the final three target months test accuracy.')
        st.caption('Tuning searches tree counts and depth, or Ridge regularization. Rules with unavailable history fall back to the last price. Training may take several minutes.')
        if st.button('Train & compare models',type='primary',disabled=not units or not models):
            ss.pop('v4run',None)
            bar=st.progress(0)
            run=train(panel,nums,units,models,folds,3 if mode.startswith('Tune') else 1,lambda x,m:bar.progress(x,text=m))
            raw=package(run,inputs)
            release(raw)
            ss.v4run=(run,raw)
            st.success('Training complete. Review the evaluation table before publishing.')
    if 'v4run' not in ss:
        if stage!='Train & tune':st.info('Choose Train & tune to run models for this snapshot.')
        return
    run,raw=ss.v4run
    if run['skipped']:st.warning('Insufficient history or no current observations for '+', '.join(run['skipped']))
    st.caption('Latest completed run · '+', '.join(run['metrics_pairwise'].Method.unique())+' · '+str(run['folds'].Fold.max())+' folds. Changing controls requires a new run.')
    if stage in ['Train & tune','Evaluation']:
        st.subheader('4 · Evaluation metrics')
        st.caption('Lower MAE and RMSE are better. MAPE is a percentage. Selection uses validation MAE, not the test scores.')
        metrics=run['metrics_pairwise']
        st.dataframe(metrics.round(5),hide_index=True)
        st.download_button('Download evaluation table',metrics.to_csv(index=False),'metrics.csv')
        st.dataframe(run['selection'].round(4),hide_index=True)
        with st.expander('Cross-validation folds and tuning results'):
            st.dataframe(run['folds'].round(5),hide_index=True)
            st.download_button('Download fold results',run['folds'].to_csv(index=False),'folds.csv')
        unit=st.selectbox('Evaluation unit',metrics.Unit.unique())
        st.bar_chart(metrics[metrics.Unit==unit].pivot(index='Method',columns='Horizon',values='MAE').rename(columns=lambda h:f'{h} mo'),stack=False)
        test=run['test_predictions']
        st.caption('Median observed and predicted prices by target month, selected unit')
        st.line_chart(test[test.Unit==unit].groupby('TargetDate')[['Actual','Prediction']].median())
    if stage=='Forecast & publish':
        st.subheader('5 · Preview forecasts')
        f=run['future_forecasts']
        outlook(f.copy())
        st.download_button('Download forecasts',f.to_csv(index=False),'future_forecasts.csv')
        st.download_button('Download models and results',raw,'v4_results.zip')
        if st.button('Archive trained release'):
            snapshot_save(KINDS[-1],'V4_'+str(f.Date.max().date())+'.zip',raw,f,api)
            st.success('Saved in Data & models. Review and publish there when ready.')
        if st.checkbox('I reviewed the dates, screening and held-out metrics.',key=hashlib.sha256(raw).hexdigest()):
            if st.button('Archive and publish forecasts',type='primary'):
                k,_=snapshot_save(KINDS[-1],'V4_'+str(f.Date.max().date())+'.zip',raw,f,api)
                api[0]()
                api[3]('publications',payload=dict(asset=k,actor=api[1]))
                st.success('Published. Open Forecasts to view this release.')


def training_download(assets,selected,store):
    from zipfile import ZipFile, ZIP_DEFLATED
    use=[a for a in assets if a['id'] in selected and a['kind'] in SOURCES]
    signature=tuple(a['id'] for a in use)
    st.caption('Includes the same screened prices and external updates as Pipeline. For local prices, include the market exchange observations in the WFP file.')
    if any(a['kind']=='Exchange rates' and a['id'] in selected for a in assets):
        st.warning('National exchange-rate files are excluded. Screened USD prices already use local WFP rates.')
    if st.button('Build training ZIP',disabled=not use):
        st.session_state.pop('prepared_zip',None)
        with st.spinner('Preparing screened prices and external observations…'):
            d,e,_=prepare([(a['kind'],get_raw(a,store)) for a in use])
            buffer=io.BytesIO()
            with ZipFile(buffer,'w',ZIP_DEFLATED) as z:
                z.writestr('prices.csv',d.to_csv(index=False))
                if len(e):z.writestr('external.csv',e.to_csv(index=False))
            st.session_state.prepared_zip=(signature,buffer.getvalue(),len(d),len(e))
    ready=st.session_state.get('prepared_zip')
    if ready and ready[0]==signature:
        st.success(f'ZIP ready · {ready[2]:,} screened prices and {ready[3]:,} external observations. Download below.')
        st.download_button('Download training ZIP',ready[1],'training.zip','application/zip',type='primary',on_click='ignore')
