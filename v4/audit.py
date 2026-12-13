from io import BytesIO
import pandas as pd

def source(raw):
    d=pd.read_csv(BytesIO(raw),low_memory=False)
    if not set('date market commodity currency unit price usdprice'.split())<=set(d):
        return None
    d=d[~d.date.astype(str).str.startswith('#')].copy()
    d['month']=pd.to_datetime(d.date,errors='coerce').dt.strftime('%Y-%m')
    for col in ('price','usdprice'):
        d[col]=pd.to_numeric(d[col],errors='coerce')
    d['implied']=d.price/d.usdprice.where(d.usdprice>0)
    return d

def audit(raw,st):
    d=source(raw)
    if d is None:
        return
    r=d[d.commodity.str.lower().eq('exchange rate')]
    p=d.drop(r.index)
    st.subheader('Source currency audit')
    st.text('Currency and observed values\n'+p.groupby('currency').agg(rows=('price','size'),usd_present=('usdprice','count'),median_implied=('implied','median')).to_string())
    st.text('Exchange rate ranges\n'+r.groupby(['currency','unit','pricetype','priceflag']).price.agg(['size','min','median','max']).to_string())
    st.text('Exchange rate history\n'+r.groupby([r.month.str[:4],'currency']).price.median().unstack().to_string())
    st.text('Implied conversion by year\n'+p.groupby([p.month.str[:4],'currency']).implied.median().unstack().to_string())
    q=d[((d.market=='Buloburto') & d.month.between('2025-09','2026-01')) | ((d.market=='Ceel Barde') & (d.month=='2026-08')) | ((d.market=='Laas Caanood') & (d.month=='2026-05'))]
    st.text('Source examples\n'+q[q.commodity.isin(['Exchange rate','Fuel (diesel)','Maize (white)','Livestock (Goat)'])][['month','market','commodity','unit','currency','price','usdprice','implied']].round(3).to_string(index=False))
    st.text('Markets with exchange observations\n'+r.groupby('currency').market.unique().apply(lambda a:', '.join(a)).to_string(max_colwidth=900))
    st.text('Price flags\n'+p.groupby(['currency','priceflag','pricetype']).size().to_string())
    st.download_button('Download currency audit',d.to_csv(index=False),'source_audit.csv')
