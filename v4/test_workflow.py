"""Synthetic inputs only. Run with python test_workflow.py."""
from forecasting import HIST, EXTRA, prepare, panel_data, train, package
from data_v4 import release
import pandas as pd
from workflow import TEMPLATES

def data(header,rows):
    return (TEMPLATES[header]+'\n'+'\n'.join(rows)+'\n').encode()

def month_rows(day,amount):
    first=f'{day},Bay,Baidoa,Baidoa,10,'
    return [first+f'Maize,KG,actual,Retail,SOS,{amount},',first+'Exchange rate,USD/LCU,actual,Retail,SOS,30000,']

dates=pd.date_range('2020-01-01',periods=60,freq='MS').strftime('%Y-%m-%d')
rows=[r for i,t in enumerate(dates) for r in month_rows(t,15000+i)]
history=data(HIST,rows)
correction=data(HIST,month_rows(dates[-1],18000)+month_rows('2025-01-01',19500))
extra=data(EXTRA,['2024-01-01,2024-03-01,Transport,Bay,,,5'])
prices,ext,report=prepare([(HIST,history),(HIST,correction),(EXTRA,extra)])
assert len(prices)==61 and prices.Price_USD.iloc[-2:].tolist()==[.6,.65]
panel,nums=panel_data(prices,ext)
assert panel[panel.Date<'2024-03-01'].ext_Transport.isna().all()
assert panel[panel.Date>='2024-03-01'].ext_Transport.eq(5).all()
result=train(panel,nums,['KG'],['Ridge residual'],2,3,lambda *a:None)
assert len(result['folds'])==36
assert result['metrics_pairwise'].Selected.sum()==3
out,meta=release(package(result,{}))
assert out.TargetDate.tolist()==['2025-02-01','2025-03-01','2025-04-01']
print('Corrections, increments, publication dates, tuning and release passed')
