from io import BytesIO
import json
import zipfile
import numpy as np
import pandas as pd

KEY = ['Region','District','Market','Commodity','Unit','PriceType']
EXT = ['Date','AvailableDate','Feature','Region','District','Market']
KINDS = ['Prices','Rainfall','Conflict','World prices','Exchange rates','Model release']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalize(raw, kind):
    df = pd.read_csv(BytesIO(raw), dtype=str, keep_default_na=False)
    cols = KEY + EXT + ['Price_USD','Price','Currency','Rate','Value','Flag',
                        'Forecast','TargetDate','Horizon','Lower90','Upper90','UsedMethod']
    alias = {x.lower():x for x in cols}
    alias.update(priceflag='Flag', admin1='Region', admin2='District', usdprice='Price_USD')
    alias['price(usd)'] = 'Price_USD'
    if kind in KINDS[1:4]:
        alias.update(month='Date', available_date='AvailableDate')
    if kind=='World prices':
        alias.update(world_price='Price',world_price_usd='Price_USD',indicator='Feature',series='Feature')
    if kind=='Conflict':
        alias.update(events='events',fatalities='fatalities')
    if kind=='Rainfall':
        alias['rainfall_mm']='Value'
    df.columns = [alias.get(c.strip().lower(), c.strip()) for c in df]
    require(df.columns.is_unique and len(df), 'Check duplicate columns or empty file.')
    for c in df:
        df[c] = df[c].str.strip()
    require('Date' in df, 'Include Date.')
    df = df[~df.Date.str.startswith('#')].copy()
    inferred = False
    measures = [c for c in ('events','fatalities') if c in df] if kind=='Conflict' else []
    source_rows = len(df)
    if kind in KINDS[1:4]:
        month = pd.to_datetime(df.Date,format='mixed',errors='coerce')
        require(month.notna().all(), 'Month must include a year, e.g. 2025-01.')
        df['Date'] = month.dt.strftime('%Y-%m-01')
        if 'AvailableDate' not in df:
            inferred = True
            df['AvailableDate'] = (month + pd.offsets.MonthBegin(1)).dt.strftime('%Y-%m-%d')
        if kind=='Rainfall' and 'Region' in df:
            require(df.Region.ne('').all() or df.Region.eq('').all(), 'Check blank rainfall regions.')
    if kind == 'Prices':
        if 'Price_USD' in df:
            keep, numbers = ['Price_USD'], ['Price_USD']
        else:
            keep, numbers = ['Price','Currency'], ['Price']
        keys = KEY + ['Date']
    elif kind == 'Exchange rates':
        keys, keep, numbers = ['Date','Currency'], ['Rate'], ['Rate']
    elif kind == 'Model release':
        keys = KEY + ['Date','TargetDate']
        keep = ['Forecast','Horizon','Lower90','Upper90','UsedMethod']
        numbers = ['Forecast','Horizon']
    else:
        for c in KEY[:3]:
            if c not in df:
                df[c] = ''
        if kind=='World prices':
            ids = [c for c in EXT if c!='Feature']
            labels = [c for c in ['Commodity','Unit','Currency'] if c in df]
            values = [c for c in df if c not in ids+labels+['Feature']]
            require(values, 'Provide a monthly value or named commodity columns.')
            if 'Feature' in df and len(values)==1 and not labels:
                df = df.rename(columns={values[0]:'Value'})
            else:
                require('Feature' not in df,'Use either Feature and Value, or one price column per commodity.')
                df = df.melt(id_vars=ids+labels,value_vars=values,var_name='Feature',value_name='_observed')
                df = df.rename(columns={'_observed':'Value'})
                for label in labels:
                    require(df[label].ne('').all(),'Blank '+label)
                    df['Feature'] += '_'+df[label]
                df['Feature'] = 'world_'+df.Feature
                measures = values
            df = df[~df.Value.str.lower().isin(['','na','n/a','nan','..','...','null'])].copy()
            require(len(df)>0, 'No observed world prices.')
            require(not df.duplicated(EXT).any(),'Duplicate world price for the same series, date and release.')
        elif measures:
            require('Value' not in df and 'Feature' not in df,'Use separate count columns or Feature and Value, not both.')
            df = df.melt(id_vars=[c for c in EXT if c!='Feature'],value_vars=measures,
                         var_name='Feature',value_name='Value')
            df['Feature'] = 'conflict_'+df.Feature
            counts = pd.to_numeric(df.Value,errors='coerce')
            require((counts.ge(0) & counts.mod(1).eq(0)).all(),'Events and fatalities must be nonnegative whole counts.')
            require(not df.duplicated(EXT).any(),'Duplicate conflict counts for the same location, date and release.')
        if 'Feature' not in df:
            df['Feature'] = kind
        keys, keep, numbers = EXT, ['Value'], ['Value']
    missing = set(keys+keep)-set(df)
    require(not missing, 'Missing columns: '+', '.join(sorted(missing)))
    issues = []
    if kind == 'Prices':
        reasons = pd.Series('',index=df.index,dtype=str)
        def flag(mask, why):
            reasons.loc[mask] += why+'; '
        if 'Flag' in df:
            flag(df.Flag.str.lower().isin(['forecast','projected','prediction','estimated','imputed']), 'Non-observed price')
        flag(df.Commodity.str.lower().eq('exchange rate'), 'Exchange rate row')
        for col in keys+keep:
            flag(df[col].eq(''), 'Blank '+col)
        flag(pd.to_datetime(df.Date,errors='coerce',format='mixed').isna(), 'Invalid date')
        price = pd.to_numeric(df[numbers[0]],errors='coerce')
        flag(~np.isfinite(price) | price.le(0), 'Invalid '+numbers[0])
        bad = reasons.ne('')
        issues = pd.DataFrame({'CSV row':df.index[bad]+2,'Reason':reasons[bad].str.rstrip('; '),
                               'Market':df.loc[bad,'Market'],'Commodity':df.loc[bad,'Commodity']}).to_dict('records')
        df = df.loc[~bad].copy()
        require(len(df), 'No usable prices. '+str(reasons.value_counts().head(5).to_dict()))
        df['Date'] = pd.to_datetime(df.Date,format='mixed').dt.strftime('%Y-%m-%d')
    df = df[keys+keep].copy()
    require(len(df), 'No eligible records.')
    for c in df:
        if c in ['Lower90','Upper90'] or (keys == EXT and c in KEY[:3]):
            continue
        require(df[c].ne('').all(), 'Blank field: '+c)
        if c.endswith('Date'):
            dt = pd.to_datetime(df[c],errors='coerce')
            require(dt.notna().all(), 'Use ISO dates in '+c)
            df[c] = dt.dt.strftime('%Y-%m-%d' if c=='AvailableDate' else '%Y-%m-01')
    for c in numbers:
        df[c] = pd.to_numeric(df[c],errors='coerce')
        require(np.isfinite(df[c]).all() and (c=='Value' or df[c].gt(0).all()), 'Check '+c)
    if keys == EXT:
        require((df.AvailableDate>=df.Date).all(), 'Availability precedes observation month.')
    if kind=='Model release':
        delta = lambda s: pd.to_datetime(s).dt.to_period('M').astype(int)
        require(df.Date.nunique()==1 and df.Horizon.isin([1,2,3]).all() and
                (delta(df.TargetDate)-delta(df.Date)==df.Horizon).all(), 'Invalid forecast horizon.')
        for c in ['Lower90','Upper90']:
            df[c] = pd.to_numeric(df[c].replace('',np.nan),errors='raise')
        require(((df.Lower90.isna() & df.Upper90.isna()) |
                 ((df.Lower90>=0)&(df.Lower90<=df.Forecast)&(df.Forecast<=df.Upper90)&np.isfinite(df.Upper90))).all(),
                'Invalid interval.')
        require(not df.duplicated(keys).any(), 'Duplicate forecast selection.')
    if measures:
        df.attrs['source_rows'] = source_rows
    if inferred:
        df.attrs['inferred_availability'] = True
    if issues:
        df.attrs["issues"] = issues
    return df


def release(raw):
    with zipfile.ZipFile(BytesIO(raw)) as z:
        for name, limit in [('manifest.json',1000000),('future_forecasts.csv',30000000),('models.joblib',500000000)]:
            require(z.namelist().count(name)==1 and 0<z.getinfo(name).file_size<=limit,'Check '+name)
        manifest = json.loads(z.read('manifest.json'))
        require(manifest.get('demo') is False, 'Only production V4 exports can be published.')
        df = normalize(z.read('future_forecasts.csv'),'Model release')
        require(str(manifest.get('as_of',''))[:10]==df.Date.iloc[0], 'Manifest date mismatch.')
        return df, manifest


def combine(kind, batches):
    frames = [normalize(b,kind) for b in batches]
    require(all(list(f)==list(frames[0]) for f in frames),'Use one consistent price format per history.')
    df = pd.concat(frames,ignore_index=True)
    if kind=='Prices':
        keys = KEY+['Date']+(['Currency'] if 'Currency' in df else [])
    elif kind=='Exchange rates':
        keys = ['Date','Currency']
    else:
        keys = EXT
    return df.drop_duplicates(keys,keep='last').sort_values('Date').to_csv(index=False).encode()
