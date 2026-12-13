from unittest.mock import patch, Mock
from streamlit.testing.v1 import AppTest
from data_v4 import *
from uuid import uuid4

csv = b'Region,District,Market,Commodity,Unit,PriceType,Date,TargetDate,Horizon,Forecast,Lower90,Upper90,UsedMethod\n'+b''.join(f'Bay,Baidoa,Baidoa,Maize,KG,Retail,2026-09-01,2026-{9+h}-01,{h},{h},0,4,Ridge\n'.encode() for h in (1,2,3))
p = b'Date,Region,District,Market,Commodity,Unit,PriceType,Price_USD\n2026-09-01,Bay,Baidoa,Baidoa,Maize,KG,Retail,1.4\n'
assert normalize(combine('Prices',[p,p.replace(b'1.4',b'1.5')]),'Prices').Price_USD.tolist()==[1.5]
for kind in KINDS[1:4]:
    assert len(normalize(b'Date,AvailableDate,Value\n2026-09-01,2026-10-01,2',kind))==1
def bundle(demo):
    b=BytesIO()
    with zipfile.ZipFile(b,'w') as z:
        z.writestr('manifest.json',json.dumps(dict(as_of='2026-09-01',demo=demo)))
        z.writestr('models.joblib',b'test')
        z.writestr('future_forecasts.csv',csv)
    return b.getvalue()
assert len(release(bundle(False))[0])==3
try:
    release(bundle(True))
    raise AssertionError
except ValueError:
    pass
uid=str(uuid4())
def mock(method,url,**kwargs):
    data = {'id':uid}
    if 'members' in url: data=[dict(id=uid,role=role)]
    if 'publications' in url: data=[dict(asset='x')]
    if 'assets' in url: data=[]
    if 'admin/users' in url: data={'users':[dict(id=uid,email='test@example.org')]}
    r=Mock(content=csv)
    r.json.return_value=data
    return r
with patch('requests.request',mock):
    a=AppTest.from_file('app.py')
    a.secrets.update(dict(SUPABASE_URL='https://example.org',SUPABASE_ANON_KEY='anon',SUPABASE_SERVICE_ROLE_KEY='service'))
    role='User'
    a.run()
    assert not a.exception and a.button[0].label=='Sign in'
    a.session_state['token']='test'
    role='User'
    a.run()
    assert not a.exception and a.radio[0].options==['Forecasts']
    a.selectbox[-1].select('2026-12-01').run()
    assert a.metric[0].value=='$3.000'
    role='Admin'
    a.run()
    for page in ['Data & models','Upload','Access']:
        a.radio[0].set_value(page).run()
        assert not a.exception
    role='Suspended'
    a.run()
    assert a.warning and not a.radio
print('Checks passed')

wfp = b'date,admin1,admin2,market,commodity,unit,priceflag,pricetype,currency,price,usdprice\n#date,#adm1,#adm2,#name,#item,#unit,#flag,#type,#cur,#price,#usd\n'
obs = b'2026-09-01,Bay,Baidoa,Baidoa,Maize,KG,actual,Retail,SOS,26000,1.0\n'
sample = wfp+obs+obs.replace(b'Bay',b'')+obs.replace(b'actual',b'forecast')+obs.replace(b'1.0\n',b'0\n')
valid = normalize(sample,'Prices')
assert valid.Price_USD.tolist()==[1.0]
assert len(valid.attrs['issues'])==3
assert valid.attrs['issues'][0]['CSV row']==4
assert normalize(combine('Prices',[sample]),'Prices').shape[0]==1
print('WFP tests passed')
rain = b'admin1,month,rainfall_mm\nBay,2024-12,0\nBanadir,2025-01,12.47\n'
monthly = normalize(rain,'Rainfall')
assert monthly.AvailableDate.tolist()==['2025-01-01','2025-02-01']
assert monthly.Value.tolist()==[0,12.47] and monthly.Region.tolist()==['Bay','Banadir']
assert monthly.attrs['inferred_availability']
assert normalize(combine('Rainfall',[rain,rain]),'Rainfall').shape[0]==2
assert normalize(b'admin1,month,rainfall_mm,AvailableDate\nBay,2024-12,0,2025-01-17','Rainfall').AvailableDate.iloc[0]=='2025-01-17'
print('Regional rainfall checks passed')
conflict = b'admin1,month,events,fatalities\nBay,2023-12,3,0\nBay,2024-01,4,5\n'
c = normalize(conflict,'Conflict')
assert len(c)==4 and c.attrs['source_rows']==2
assert c.AvailableDate.tolist()==['2024-01-01','2024-02-01']*2
export = normalize(combine('Conflict',[conflict,conflict]),'Conflict')
assert export.pivot(index='Date',columns='Feature',values='Value').to_dict('list')=={'conflict_events':[3,4],'conflict_fatalities':[0,5]}
print('Conflict round trip passed')
world_wide = b'month,maize_usd_mt,rice_usd_mt\n2025-01,208.3,452\n2025-02,210,\n'
world_long = b'month,commodity,price,unit\n2025-01,Rice,452,MT\n2025-01,Maize,208.3,MT\n'
for sample,n in [(world_wide,3),(world_long,2)]:
    world=normalize(combine('World prices',[sample,sample]),'World prices')
    assert len(world)==n and world.Feature.nunique()==2
    assert sorted(world[world.Date=='2025-01-01'].Value)==[208.3,452]
print('World price series checks passed')
