import numpy as np,pandas as pd
def audit_prices(src):
    s=src.copy()
    s=s[~s.date.astype(str).str.startswith('#')].copy()
    s['month']=pd.to_datetime(s.date).dt.strftime('%Y-%m-01')
    for k in ['price','usdprice']:s[k]=pd.to_numeric(s[k],errors='coerce')
    r=s[s.commodity.eq('Exchange rate')].copy()
    k=['currency','month','market_id']
    r=r[r.unit.eq('USD/LCU') & r.price.gt(0)]
    r['month_median']=r.groupby(['currency','month']).price.transform('median')
    r['fx_ok']=((r.currency.eq('SOS') & r.price.between(12000,60000) & ~r.market.isin(['Borama','Burco','Hargeysa'])) | (r.currency.eq('SLS') & r.price.between(5000,15000))) & (r.price/r.month_median).between(.5,2)
    rate=r[r.fx_ok].groupby(k).price.median().rename('local_per_usd').reset_index()
    p=s[~s.commodity.eq('Exchange rate')].merge(rate,on=k,how='left',validate='many_to_one')
    p['candidate_usd']=p.price/p.local_per_usd
    p['reason']=np.select([p[['admin1','admin2','market']].isna().any(axis=1),~p.unit.isin(['KG','L','Head']),~p.price.gt(0),~p.priceflag.isin(['actual','aggregate','actual,aggregate']),p.local_per_usd.isna()],['missing geography','ambiguous unit','invalid local price','unobserved','no screened local FX'],default='accepted')
    q=p[p.reason.eq('accepted')].copy().sort_values('month')
    g=q.groupby(['month','commodity','unit']).candidate_usd
    peer=g.transform('median').where(g.transform('size')>=5)
    prev=q.groupby(['market_id','commodity','unit']).candidate_usd.transform(lambda x:x.shift().rolling(6,min_periods=3).median())
    p.loc[q.index,'peer_median']=peer
    p.loc[q.index,'prior_median']=prev
    for ref in [peer.fillna(prev)]:
        ratio=q.candidate_usd/ref
        p.loc[q.index[ratio.gt(4)|ratio.lt(.25)],'reason']='extreme ratio for review'
    valid=p[p.reason.eq('accepted')].copy()
    cols={'month':'Date','admin1':'Region','admin2':'District','market':'Market','commodity':'Commodity','unit':'Unit','pricetype':'PriceType','candidate_usd':'Price_USD'}
    clean=valid[list(cols)].rename(columns=cols)
    return p,r,clean

import io,json,zipfile,hashlib,joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
from data_v4 import KEY, EXT, KINDS, normalize, require

RULES=['Last price','Moving average','Seasonal naive']
MODELS=['Ridge residual','Random Forest','XGBoost','XGB residual','XGB half correction']
BASE=['Month','Year','sin_month','cos_month','last_price','lag1','lag2','lag3','lag6','lag12','roll3','roll6','roll12','vol3','change1','change3']
WFP='date admin1 admin2 market market_id commodity unit priceflag pricetype currency price'.split()
EXTRA='Other external'
HIST='Historical WFP'

def read_source(kind,raw):
    d=pd.read_csv(io.BytesIO(raw),low_memory=False)
    d.columns=d.columns.str.strip().str.lower()
    require(d.columns.is_unique,'Duplicate columns')
    if kind in ['Prices',HIST] and set(WFP)<=set(d):
        d=d[~d.date.astype(str).str.startswith('#')].copy()
        if 'usdprice' not in d: d['usdprice']=np.nan
        d['date']=pd.to_datetime(d.date,errors='coerce').dt.strftime('%Y-%m-01')
        d['market_id']=pd.to_numeric(d.market_id,errors='coerce')
        d['price']=pd.to_numeric(d.price,errors='coerce')
        for col in ['currency','commodity','market','priceflag','pricetype','unit','admin1','admin2']:
            d[col]=d[col].astype('string').str.strip().astype(object).replace({pd.NA:np.nan})
        d.currency=d.currency.str.upper()
        require(len(d)>0 and d.date.notna().all() and d.market_id.notna().all(),'Check dates and numeric market IDs.')
        require(d.price.gt(0).all() and np.isfinite(d.price).all(),'Local prices must be finite and positive.')
        require(d.currency.isin(['SOS','SLS']).all(),'Use SOS or SLS for raw WFP observations.')
        return 'local',d
    if kind in ['Prices',HIST]:
        x=normalize(raw,'Prices')
        require('Price_USD' in x,'Supply the original WFP layout including market_id and priceflag or a verified Price_USD file.')
        return 'usd',x
    if kind==EXTRA:
        require({'date','availabledate','feature','value'}<=set(d),'Include Date, AvailableDate, Feature and Value.')
    return 'external',normalize(raw,kind)

def prepare(batches):
    local=[];converted=[];ext=[];ledger=pd.DataFrame()
    for order,(kind,raw) in enumerate(batches):
        fmt,d=read_source(kind,raw)
        d.attrs={}
        if fmt=='external': ext.append(d)
        elif fmt=='local':
            d['_order']=order
            local.append(d)
        else:
            d['_order']=order
            converted.append(d)
    if local:
        s=pd.concat(local,ignore_index=True)
        s=s.drop_duplicates(['market_id','date','commodity','unit','pricetype','currency'],keep='last')
        ledger,rates,clean=audit_prices(s)
        clean['_order']=ledger.loc[clean.index,'_order']
        converted.append(clean)
    require(converted,'Select historical WFP data.')
    prices=pd.concat(converted,ignore_index=True).sort_values('_order',kind='stable').drop_duplicates(KEY+['Date'],keep='last').drop(columns='_order')
    require(len(prices)>0,'No eligible prices. Include exchange rates for the same market and month.')
    pricecols=KEY+['Date','Price_USD']
    prices=prices[pricecols].sort_values(KEY+['Date']).reset_index(drop=True)
    external=pd.concat(ext,ignore_index=True).drop_duplicates(EXT,keep='last') if ext else pd.DataFrame(columns=EXT+['Value'])
    return prices,external,ledger

def panel_data(prices,external):
    prices=prices.copy()
    prices.Date=pd.to_datetime(prices.Date)
    prices.Price_USD=prices.Price_USD.astype(float)
    dates=pd.date_range(prices.Date.min(),prices.Date.max(),freq='MS')
    require(len(dates)<=1200,'Check date range.')
    prices['SeriesID']=prices.groupby(KEY).ngroup()
    require(prices.SeriesID.nunique()*len(dates)<800000,'Reduce markets or date range for this run.')
    wide=prices.pivot(index='SeriesID',columns='Date',values='Price_USD').reindex(columns=dates)
    ids=prices.drop_duplicates('SeriesID').set_index('SeriesID')[KEY]
    panel=wide.reset_index().melt(id_vars='SeriesID',var_name='Date',value_name='Price_USD').join(ids,on='SeriesID')
    panel.Date=pd.to_datetime(panel.Date)
    bounds=prices.groupby('SeriesID').Date.agg(['min','max'])
    panel=panel[panel.Date.between(panel.SeriesID.map(bounds['min']),panel.SeriesID.map(bounds['max']))].sort_values(['SeriesID','Date']).reset_index(drop=True)
    g=panel.groupby('SeriesID').Price_USD
    panel['last_price']=panel.Price_USD
    for k in [1,2,3,6,12]: panel[f'lag{k}']=g.shift(k)
    for k in [3,6,12]: panel[f'roll{k}']=g.transform(lambda x:x.rolling(k,min_periods=max(2,k//2)).mean())
    panel['vol3']=g.transform(lambda x:x.rolling(3,min_periods=2).std())
    for k in [1,3]: panel[f'change{k}']=panel.last_price/panel[f'lag{k}']-1
    nums=BASE.copy()
    e=external.copy()
    e['Date']=pd.to_datetime(e.Date)
    e['AvailableDate']=pd.to_datetime(e.AvailableDate)
    geo=KEY[:3]
    for name,z in e.groupby('Feature'):
        scope=z[geo].ne('').drop_duplicates()
        require(len(scope)==1,'Use one geographic level per feature: '+name)
        keys=[k for k in geo if scope.iloc[0][k]]
        col='ext_'+name
        require(col not in nums,'Conflicting feature names')
        panel[col]=np.nan;panel[col+'_age']=np.nan
        for loc,t in (z.groupby(keys) if keys else [((),z)]):
            match=np.ones(len(panel),dtype=bool)
            for key,value in zip(keys,loc if isinstance(loc,tuple) else (loc,)):
                match &= panel[key].eq(value).to_numpy()
            if not match.any():continue
            t=t.sort_values(['AvailableDate','Date'])
            t=t[t.Date.eq(t.Date.cummax())].drop_duplicates('AvailableDate',keep='last')
            obs=t.set_index('AvailableDate')[['Value','Date']].reindex(dates+pd.offsets.MonthEnd(0),method='ffill')
            obs.index=dates
            origin=panel.loc[match,'Date']
            dated=origin.map(obs.Date)
            panel.loc[match,col]=origin.map(obs.Value)
            panel.loc[match,col+'_age']=(origin.dt.year-dated.dt.year)*12+origin.dt.month-dated.dt.month
        require(panel.loc[panel.Price_USD.notna(),col].notna().any(),'No matching prices for '+name)
        nums.extend([col,col+'_age'])
        for lag in (1,3):
            k=f'{col}_lag{lag}'
            panel[k]=panel.groupby('SeriesID')[col].shift(lag)
            nums.append(k)
    return panel,nums

def horizon(panel,h):
    q=panel.copy()
    g=q.groupby('SeriesID').Price_USD
    q['Actual']=g.shift(-h)
    q['Seasonal naive']=g.shift(12-h)
    q['Moving average']=q.roll3
    q['Last price']=q.last_price
    q['Horizon']=h
    q['TargetDate']=q.Date+pd.DateOffset(months=h)
    q['Month']=q.TargetDate.dt.month
    q['Year']=q.TargetDate.dt.year
    q['sin_month']=np.sin(2*np.pi*q.Month/12)
    q['cos_month']=np.cos(2*np.pi*q.Month/12)
    return q[q.last_price.notna()]

def predict(train,q,nums,name,setting=0):
    if name in RULES:return q[name].fillna(q.last_price).to_numpy(),None
    if name=='Random Forest':
        model=RandomForestRegressor(n_estimators=[20,40,50][setting],max_depth=[8,5,12][setting],min_samples_leaf=3,n_jobs=1,random_state=42)
    elif name=='Ridge residual':model=Ridge(alpha=[10,1,100][setting],solver='lsqr')
    else:model=XGBRegressor(n_estimators=[20,40,60][setting],max_depth=[3,2,4][setting],learning_rate=.06,reg_lambda=5,n_jobs=1,random_state=42,verbosity=0)
    pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),KEY),('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),nums)])
    fit=Pipeline([('pre',pre),('model',model)])
    residual=name in ['Ridge residual','XGB residual','XGB half correction']
    fit.fit(train[KEY+nums],train.Actual-train.last_price if residual else train.Actual)
    y=fit.predict(q[KEY+nums])
    if residual:y=q.last_price.to_numpy()+y*(.5 if name=='XGB half correction' else 1)
    return np.where(np.isfinite(y)&(y>0),y,q.last_price),fit

def settings(name,i):
    if name in RULES:return 'Rule'
    if name=='Ridge residual':return f'alpha={[10,1,100][i]}'
    depth=([8,5,12] if name=='Random Forest' else [3,2,4])[i]
    trees=([20,40,50] if name=='Random Forest' else [20,40,60])[i]
    return f'{trees} trees, depth {depth}'

def format_forecast(future,method,y,radius):
    frame=future[KEY+['Date','TargetDate','Horizon']].copy()
    frame['UsedMethod']=method
    if method in RULES:
        frame.loc[future[method].isna(),'UsedMethod']='Last price'
    frame['Forecast']=y
    frame['Lower90']=np.maximum(y-radius,0)
    frame['Upper90']=y+radius
    return frame

def train(panel,nums,units,models,folds,grid,progress):
    cutoff=panel.Date.max()
    results=[];cv=[];forecasts=[];predictions=[];fits={};selected=[];skipped=[]
    for j,unit in enumerate(units):
        for h in (1,2,3):
            progress((3*j+h-1)/(3*len(units)),f'{unit} · {h} month horizon')
            q=horizon(panel[panel.Unit.eq(unit)],h)
            future=q[q.Date.eq(cutoff)]
            d=q.dropna(subset=['Actual'])
            test_start=cutoff-pd.DateOffset(months=h+2)
            cal_start=test_start-pd.DateOffset(months=h+2)
            origins=[cal_start-pd.DateOffset(months=h+2*i) for i in reversed(range(folds))]
            cal=d[d.Date.ge(cal_start)&d.TargetDate.le(test_start)]
            test=d[d.Date.ge(test_start)&d.TargetDate.le(cutoff)]
            splits=[(d[d.TargetDate<=o],d[d.Date==o]) for o in origins]
            if future.empty or test.empty or cal.empty or any(len(t)<24 or v.empty for t,v in splits):
                skipped.append(f'{unit} · {h} month(s)')
                continue
            scores={}
            for name in RULES+models:
                trials=[]
                for i in range(1 if name in RULES else grid):
                    errs=[]
                    for fold,(past,val) in enumerate(splits):
                        y,_=predict(past,val,nums,name,i)
                        err=val.Actual.to_numpy()-y
                        errs.extend(err)
                        cv.append(dict(Unit=unit,Horizon=h,Method=name,Settings=settings(name,i),Fold=fold+1,
                            Origin=origins[fold].date(),Train=len(past),Validation=len(val),MAE=np.abs(err).mean(),RMSE=np.sqrt((err**2).mean())))
                    trials.append((np.abs(errs).mean(),i))
                scores[name]=min(trials)
            winner=min(scores,key=lambda m:scores[m][0])
            chosen=scores[winner][1]
            cal_y,_=predict(d[d.TargetDate<=cal_start],cal,nums,winner,chosen)
            errors=np.sort(np.abs(cal.Actual.to_numpy()-cal_y))
            radius=errors[min(len(errors),int(np.ceil(.9*(len(errors)+1))))-1] if len(errors)>=20 else np.nan
            for name,(cvmae,i) in scores.items():
                y,_=predict(d[d.TargetDate<=test_start],test,nums,name,i)
                err=test.Actual.to_numpy()-y
                results.append(dict(Unit=unit,Horizon=h,Method=name,Selected=name==winner,Settings=settings(name,i),CV_MAE=cvmae,
                    N=len(test),MAE=np.abs(err).mean(),RMSE=np.sqrt((err**2).mean()),MAPE=100*np.abs(err/test.Actual.to_numpy()).mean(),
                    R2=r2_score(test.Actual,y) if len(test)>1 else np.nan))
                if name==winner:
                    predictions.append(test[KEY+['Date','TargetDate','Horizon','Actual']].assign(Prediction=y,Method=name))
            y,fit=predict(d,future,nums,winner,chosen)
            fits[unit,h]=dict(method=winner,model=fit,radius=radius,features=KEY+nums)
            forecasts.append(format_forecast(future,winner,y,radius))
            selected.append(dict(Unit=unit,Horizon=h,Method=winner,Radius=radius,Calibration=len(cal),
                Coverage=(np.abs(test.Actual.to_numpy()-predictions[-1].Prediction.to_numpy())<=radius).mean() if np.isfinite(radius) else np.nan))
    require(forecasts,'Insufficient history for complete chronological splits. Try fewer folds or include earlier observations.')
    progress(1.,'Evaluation complete')
    return dict(future_forecasts=pd.concat(forecasts),metrics_pairwise=pd.DataFrame(results),folds=pd.DataFrame(cv),
        selection=pd.DataFrame(selected),test_predictions=pd.concat(predictions),fits=fits,skipped=skipped)

def package(result,inputs):
    f=result['future_forecasts']
    meta=dict(demo=False,as_of=str(f.Date.max()),inputs=inputs,skipped=result['skipped'],
              limitations='Origin month prices assumed available. Review FX and external publication dates. Residual models add predictions to last price, halved for half correction.')
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json',json.dumps(meta,indent=2))
        for k,v in result.items():
            if isinstance(v,pd.DataFrame):z.writestr(k+'.csv',v.to_csv(index=False))
        m=io.BytesIO()
        joblib.dump(result['fits'],m,compress=3)
        z.writestr('models.joblib',m.getvalue())
    return buf.getvalue()

# Refit the initial, previously evaluated release using only its original snapshots.
INITIAL={'Prices':'wfp_food_prices_som (1).csv','Rainfall':'rainfall_monthly.csv',
         'Conflict':'conflict_monthly.csv','World prices':'world_prices_monthly.csv'}
def initial_release(batches):
    prices,ext,_=prepare(batches)
    prices=pd.read_csv(io.BytesIO(prices.to_csv(index=False).encode()))
    ext=ext[ext.Date.between('2011-09-01','2026-08-01')]
    require(len(prices)==29596 and len(ext)==10620 and prices.Date.max()=='2026-08-01','Check original V4 archive coverage.')
    panel,nums=panel_data(prices,ext)
    choices={'KG':[('Last price',.28888892857142845),('Last price',.40830990994011995),('XGB residual',.4847112995487337)],
             'L':[('Last price',.22756566504943554),('XGB half correction',.36375872478460836),('Random Forest',.4749791156786154)]}
    output=[]
    for unit,options in choices.items():
        for h,(name,radius) in enumerate(options,1):
            q=horizon(panel[panel.Unit.eq(unit)],h)
            future=q[q.Date.eq(panel.Date.max())]
            y,_=predict(q.dropna(subset=['Actual']),future,nums,name)
            output.append(format_forecast(future,name,y,radius))
    f=pd.concat(output,ignore_index=True)
    require(len(f)==1494 and fingerprint(f)==EXPECTED,'Historical release verification failed. Import the original model ZIP in Upload.')
    return f

def fingerprint(f):
    cols=KEY+['TargetDate','UsedMethod','Forecast','Lower90','Upper90']
    data=f[cols].sort_values(KEY+['TargetDate']).to_csv(index=False,float_format='%.3f',date_format='%Y-%m-%d')
    return hashlib.sha256(data.encode()).hexdigest()
EXPECTED='c76df796bb6a5c218c80d55a76601a90e61045372d09ef09c94e07ba21382955'
