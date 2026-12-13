"""Streamlit Community Cloud entry point for Somalia V4."""
import hashlib
import uuid
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED, BadZipFile
import requests
import pandas as pd
import streamlit as st
from data_v4 import normalize, release, combine, KINDS, KEY

st.set_page_config(page_title="Somalia | Market outlook",page_icon="🇸🇴",layout="wide")
st.markdown("""<style>
.block-container{max-width:1150px;padding-top:4rem}
[data-testid="stMetric"]{background:#103d46;color:#fff;padding:1.25rem;border-radius:14px}
[data-testid="stMetric"] *{color:white}
</style>""",unsafe_allow_html=True)
st.caption('SOMALIA   /   MARKET INTELLIGENCE                                      •   V4')
st.title('Food price outlook')
try:
    URL = st.secrets['SUPABASE_URL'].rstrip('/')
    PUBLIC = st.secrets['SUPABASE_ANON_KEY']
    SERVICE = st.secrets['SUPABASE_SERVICE_ROLE_KEY']
except (FileNotFoundError,KeyError):
    st.info('The administrator is connecting secure storage. Forecasts are unavailable until setup is complete.')
    st.stop()


def api(path, method='GET', *, token=None, body=None, binary=None):
    key = PUBLIC if token is not None else SERVICE
    headers = {'apikey':key}
    if token:
        headers['Authorization'] = 'Bearer '+token
    elif not key.startswith('sb_'):
        headers['Authorization'] = 'Bearer '+key
    if binary is not None:
        headers['Content-Type']='application/octet-stream'
    r = requests.request(method,URL+path,headers=headers,json=body,data=binary,timeout=60)
    r.raise_for_status()
    if path.startswith('/storage/'):
        return r.content
    return r.json() if r.content else None


def table(name,query='',payload=None):
    path = '/rest/v1/v4_'+name+'?'+query
    if payload is not None:
        return api(path,'POST',body=payload)
    return api(path)


def identity():
    uid = str(uuid.UUID(api('/auth/v1/user',token=st.session_state.token)['id']))
    rows = table('members','id=eq.'+uid)
    return uid, rows[0]['role'] if rows else 'Suspended'


@st.cache_data(ttl=120,show_spinner=False)
def check_connection():
    # Exercise each service without returning any private records to the UI.
    api('/auth/v1/settings',token='')
    for name in ['members','assets','publications']:
        table(name,'select=id&limit=0')
    api('/storage/v1/bucket/somalia-v4')
    return True


def authenticate():
    if 'token' not in st.session_state:
        try:
            check_connection()
        except requests.RequestException:
            st.error('The database connection needs attention. Contact the V4 administrator.')
            st.stop()
        st.write('Sign in to explore monthly forecasts for Somali markets.')
        with st.form('login',clear_on_submit=True):
            email = st.text_input('Email')
            password = st.text_input('Password',type='password')
            if st.form_submit_button('Sign in',type='primary'):
                result = api('/auth/v1/token?grant_type=password','POST',token='',
                             body={'email':email.strip(),'password':password})
                st.session_state.token = result['access_token']
                st.rerun()
        st.caption('Connected to Supabase · Access by invitation only')
        st.stop()
    if st.sidebar.button('Sign out'):
        token = st.session_state.token
        st.session_state.clear()
        try:
            api('/auth/v1/logout?scope=local','POST',token=token)
        except requests.RequestException:
            pass
        st.rerun()
    uid, role = identity()
    if role not in ['Admin','User']:
        st.warning('Access is disabled. Contact your administrator.')
        st.stop()
    st.sidebar.caption(role+' account')
    return uid, role


def admin():
    if identity()!=(uid,'Admin'):
        st.stop()


def store(key, data=None):
    return api('/storage/v1/object/somalia-v4/'+key,'GET' if data is None else 'POST',binary=data)


def active():
    rows = table('publications','order=id.desc&limit=1')
    return rows[0]['asset'] if rows else None


def outlook(df=None):
    if df is None:
        current=active()
        if current:
            df=normalize(store(current+'.csv'),'Model release')
        else:
            from workflow import historical
            try:
                df=historical(inventory(),store)
            except ValueError as error:
                st.error(str(error) if role=='Admin' else 'Historical forecasts are being verified.')
                return
            if df is None:
                st.info('No forecasts published yet.')
                return
            st.caption('V4 · Four-source release · Screened market exchange rates')
    df=df.copy()
    df['TargetDate']=pd.to_datetime(df.TargetDate).dt.strftime('%Y-%m-%d')
    if pd.Timestamp(df.TargetDate.max()).to_period('M')<pd.Timestamp.now(tz='Africa/Mogadishu').tz_localize(None).to_period('M'):
        st.warning('Historical forecasts · '+pd.Timestamp(df.TargetDate.min()).strftime('%B %Y')+' – '+pd.Timestamp(df.TargetDate.max()).strftime('%B %Y')+'. These are estimates for past months.')
    st.caption(f'{df.Market.nunique()} markets · {df.Commodity.nunique()} commodities · {len(df):,} estimates')
    st.caption('USD per selected unit   •   Based on observations through '+pd.Timestamp(df.Date.iloc[0]).strftime('%B %Y'))
    with st.container(border=True):
        cols = st.columns(3)
        for i,c in enumerate(['Commodity','Market','Unit','Region','District','PriceType']):
            options = sorted(df[c].unique())
            if i>=3 and len(options)==1:
                continue
            choice = cols[i%3].selectbox('Price type' if c=='PriceType' else c,options)
            df = df[df[c]==choice]
        month = st.selectbox('Forecast month',sorted(df.TargetDate.unique()),
                             format_func=lambda v:pd.Timestamp(v).strftime('%B %Y'))
    row = df[df.TargetDate==month].iloc[0]
    a,b,c = st.columns(3)
    a.metric('Forecast · USD / '+row.Unit,f'${row.Forecast:,.3f}')
    b.metric('90% prediction interval',f'${row.Lower90:.3f} – ${row.Upper90:.3f}' if pd.notna(row.Lower90) else 'Unavailable')
    c.metric('Months ahead',int(row.Horizon))
    st.text(f'{row.Region} / {row.District} / {row.Market}  ·  {row.PriceType}  ·  {row.UsedMethod}')
    st.subheader('Available monthly forecasts')
    view = df.sort_values('TargetDate')[['TargetDate','Forecast','Lower90','Upper90','UsedMethod']]
    st.dataframe(view,hide_index=True)
    if len(view)>1:
        st.line_chart(view.set_index('TargetDate')[['Forecast','Lower90','Upper90']])
    st.caption('Forecasts are estimates. Actual market prices may fall outside the interval.')


def inventory():
    rows = []
    while True:
        page = table('assets',f'order=created.asc,id.asc&offset={len(rows)}&limit=500')
        if not page:
            return rows
        rows.extend(page)


def upload():
    kind = st.selectbox('Source',KINDS)
    model = kind==KINDS[-1]
    st.caption('Upload the complete V4 Colab ZIP.' if model else
               'Use one observation per key. The latest row replaces matching records in the training export. Originals stay archived.')
    file = st.file_uploader(kind,type=['zip' if model else 'csv'])
    if not file:
        return
    data = file.getvalue()
    if model:
        df, manifest = release(data)
        st.json(manifest,expanded=False)
    else:
        try:
            df = normalize(data,kind)
        except (ValueError,KeyError,TypeError,AttributeError) as error:
            st.error('Import stopped before archiving.')
            st.text(str(error)[:350])
            try:
                headers = pd.read_csv(BytesIO(data),nrows=0).columns
                st.text('Detected columns: '+', '.join(headers))
            except ValueError:
                st.info('Export a UTF-8 CSV with a header row.')
            return
        if df.attrs.get('inferred_availability'):
            st.warning('No publication dates supplied. Training assumes availability on the first day of the next month. Supply AvailableDate for actual release dates.')
        if kind=='Rainfall':
            st.text(f'{df.Region.nunique()} region labels · Rainfall in mm · {df.Value.min():g} to {df.Value.max():g}')
        if kind=='Prices' and df.attrs.get('issues'):
            issues = pd.DataFrame(df.attrs['issues'])
            st.warning(f'{len(issues):,} rows excluded from training. The original CSV will be preserved.')
            st.dataframe(issues.head(15),hide_index=True)
            st.download_button('Download validation report',issues.to_csv(index=False),'price_issues.csv')
        if kind=='Prices':
            st.caption('Price field: '+('USD' if 'Price_USD' in df else 'Local price and currency · check exchange rates before training'))
            st.text(f'{df.Market.nunique()} markets · {df.Commodity.nunique()} commodities')
    if kind=='World prices':
        st.text(f"{df.attrs.get('source_rows',len(df)):,} source rows · {df.Feature.nunique()} international series")
        st.dataframe(df.groupby('Feature').Value.agg(['count','min','max']).reset_index(),hide_index=True)
    elif 'source_rows' in df.attrs:
        st.text(f"{df.attrs['source_rows']:,} source rows · {df.Region.nunique()} region labels · "+', '.join(df.Feature.unique()))
    st.write(f'{len(df):,} eligible rows · {df.Date.min()} to {df.Date.max()}')
    st.dataframe(df.head(10),hide_index=True)
    digest = hashlib.sha256(data).hexdigest()
    if table('assets',f'kind=eq.{kind}&digest=eq.{digest}&select=id&limit=1'):
        st.success('Already archived. This exact file is saved under Data & models.')
        return
    st.info('Validated. Select Archive validated upload to save this file.')
    if st.button('Archive validated upload',type='primary'):
        admin()
        key = str(uuid.uuid4())
        store(key,data)
        if model:
            store(key+'.csv',df.to_csv(index=False).encode())
        table('assets',payload=dict(id=key,kind=kind,name=file.name,rows=len(df),
                                    digest=hashlib.sha256(data).hexdigest(),actor=uid))
        st.rerun()


def dashboard():
    assets = inventory()
    current = active()
    a,b,c = st.columns(3)
    a.metric('Archived files',len(assets))
    b.metric('Price rows uploaded',f"{sum(x['rows'] for x in assets if x['kind']=='Prices'):,}")
    c.metric('Model versions',sum(x['kind']==KINDS[-1] for x in assets))
    if not assets:
        st.info('Start with an upload.')
        return
    st.dataframe(pd.DataFrame(assets[::-1]),hide_index=True)
    lookup = {x['id']:x for x in assets[::-1]}
    def label(k):
        x = lookup[k]
        return f"{x['kind']} · {x['name']} · {x['created'][:16]} · {k[:6]}"
    st.write('Published model',label(current) if current else 'Initial historical release · Sep–Nov 2026 (subject to verification)')
    chosen = st.selectbox('Archived file',list(lookup),format_func=label)
    if st.checkbox('Retrieve original file'):
        raw = store(chosen)
        st.download_button('Download original',raw,file_name=lookup[chosen]['name'])
        if lookup[chosen]['kind'] in KINDS[1:4]:
            external = normalize(raw,lookup[chosen]['kind'])
            if hashlib.sha256(raw).hexdigest()!=lookup[chosen]['digest']:
                st.error('File integrity check failed.')
                st.stop()
            st.success(f'Original CSV verified · {len(external):,} rows · {external.Date.min()} to {external.Date.max()}')
            if lookup[chosen]['kind']=='World prices':
                st.text(f'{external.Feature.nunique()} international series')
                st.dataframe(external.groupby('Feature').Value.agg(['count','min','max']).reset_index(),hide_index=True)
            elif 'source_rows' in external.attrs:
                st.text(f"{external.attrs['source_rows']:,} source rows · {external.Region.nunique()} region labels")
                for feature,n in external.Feature.value_counts().items():
                    st.text(f'{feature}: {n:,} observations')
            if external.attrs.get('inferred_availability'):
                st.caption('Assumed availability on the first day of the following month.')
            st.dataframe(external.head(10),hide_index=True)
        if lookup[chosen]['kind']=='Prices':
            if hashlib.sha256(raw).hexdigest()!=lookup[chosen]['digest']:
                st.error('File integrity check failed.')
                st.stop()
            st.success('Stored CSV verified against the original upload.')
            prices = normalize(raw,'Prices')
            report = pd.DataFrame(prices.attrs.get('issues',[]))
            if not report.empty:
                st.write('Excluded rows by reason')
                for reason,count in report.Reason.value_counts().head(12).items():
                    st.text(f'{count:,} · {reason}')
                st.download_button('Download validation report',report.to_csv(index=False),'price_issues.csv')
        if lookup[chosen]['kind']==KINDS[-1]:
            with ZipFile(BytesIO(raw)) as z:
                if 'metrics_pairwise.csv' in z.namelist() and z.getinfo('metrics_pairwise.csv').file_size<5000000:
                    st.dataframe(pd.read_csv(z.open('metrics_pairwise.csv')),hide_index=True)
    if lookup[chosen]['kind']==KINDS[-1]:
        preview = normalize(store(chosen+'.csv'),'Model release')
        st.dataframe(preview.head(20),hide_index=True)
        if chosen!=current and st.checkbox('I reviewed the forecast dates and model results'):
            if st.button('Publish this version',type='primary'):
                admin()
                table('publications',payload=dict(asset=chosen,actor=uid))
                st.rerun()
    with st.expander('Publication history'):
        st.dataframe(pd.DataFrame(table('publications','order=id.desc&limit=100')),hide_index=True)
    st.subheader('Prepare Colab training data')
    selected = st.multiselect('Include archived sources',[k for k,x in lookup.items() if x['kind']!=KINDS[-1]],
                              default=[k for k,x in lookup.items() if x['kind']!=KINDS[-1]],format_func=label)
    from workflow import training_download
    try:
        training_download(assets,selected,store)
    except ValueError as error:
        st.error(str(error))


def access():
    users = api('/auth/v1/admin/users?page=1&per_page=1000')['users']
    roles = {x['id']:x['role'] for x in table('members')}
    accounts = {u['id']:u.get('email') or u['id'] for u in users}
    st.dataframe(pd.DataFrame([dict(email=email,role=roles.get(k,'No access')) for k,email in accounts.items()]),hide_index=True)
    with st.form('create',clear_on_submit=True):
        email = st.text_input('New account email')
        password = st.text_input('Initial password (12+ characters)',type='password')
        if st.form_submit_button('Create verified user account'):
            admin()
            if len(password)<12 or '@' not in email:
                st.error('Check email and password length.')
                return
            user = api('/auth/v1/admin/users','POST',body=dict(email=email.strip(),password=password,email_confirm=True))
            table('members',payload=dict(id=user['id'],role='User'))
            st.rerun()
    others = [k for k in accounts if k!=uid]
    if others:
        target = st.selectbox('Manage account',others,format_func=accounts.get)
        role = st.selectbox('New access level',['User','Suspended','Admin'],index=None)
        if role and st.button('Apply access change'):
            admin()
            if target in roles:
                api('/rest/v1/v4_members?id=eq.'+target,'PATCH',body={'role':role})
            else:
                table('members',payload=dict(id=target,role=role))
            st.rerun()


try:
    uid, role = authenticate()
    pages = {'Forecasts':outlook}
    if role=='Admin':
        from workflow import workspace
        pages.update({'Pipeline':lambda:workspace((admin,uid,store,table),inventory,outlook),'Data & models':dashboard,'Upload':upload,'Access':access})
    page = st.sidebar.radio('Workspace',list(pages),key='Workspace')
    if role=='Admin':
        def open_upload(source):
            st.session_state['Workspace']='Pipeline'
            st.session_state['stage']='Upload'
            st.session_state['update_source']=source
        st.sidebar.button('Update historical data',type='primary',on_click=open_upload,args=('Historical WFP',))
        st.sidebar.button('Upload external data',on_click=open_upload,args=('Rainfall',))
        if page in ['Forecasts','Data & models','Pipeline']:
            with st.container(border=True):
                st.markdown('**Update datasets**')
                history_col,external_col=st.columns(2)
                history_col.button('Update historical data',key='update_history',type='primary',width='stretch',on_click=open_upload,args=('Historical WFP',))
                external_col.button('Upload external data',key='update_external',width='stretch',on_click=open_upload,args=('Rainfall',))
                st.caption('Append new months or correct earlier records. Original uploads stay archived.')
    if page=='Pipeline':
        try:
            pages[page]()
        except ValueError as error:
            st.error(str(error))
    else:
        pages[page]()
except requests.HTTPError as exc:
    if exc.response.status_code in (401,403,400) and '/auth/v1/' in exc.request.url:
        st.session_state.clear()
        st.error('Authentication failed. Check account details or sign in again.')
    else:
        st.error(f'Cloud request failed ({exc.response.status_code}). Check permissions, file limits and project setup.')
except requests.RequestException:
    st.error('Connection interrupted. Refresh the dashboard before retrying.')
except (ValueError,BadZipFile,KeyError,TypeError,AttributeError):
    st.error('Check file format, required fields and dates against the V4 upload guide.')
