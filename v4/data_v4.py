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
    alias.update(admin1='Region', admin2='District', usdprice='Price_USD')
    alias['price(usd)'] = 'Price_USD'
    df.columns = [alias.get(c.strip().lower(), c.strip()) for c in df]
    require(df.columns.is_unique and len(df), 'Check duplicate columns or empty file.')
    for c in df:
        df[c] = df[c].str.strip()
    require('Date' in df, 'Include Date.')
    df = df[~df.Date.str.startswith('#')].copy()
    if kind == 'Prices':
        if 'Flag' in df:
            df = df[~df.Flag.str.lower().isin(['forecast','projected','prediction','estimated','imputed'])]
        if 'Commodity' in df:
            df = df[df.Commodity.str.lower() != 'exchange rate']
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
        if 'Feature' not in df:
            df['Feature'] = kind
        keys, keep, numbers = EXT, ['Value'], ['Value']
    missing = set(keys+keep)-set(df)
    require(not missing, 'Missing columns: '+', '.join(sorted(missing)))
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
