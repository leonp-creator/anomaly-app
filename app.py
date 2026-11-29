import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Transaction Monitor', layout='wide')

# ---- load the trained model (made in the Colab notebook) ----
# The model itself is unchanged. It is only loaded and used for scoring.
bundle = joblib.load('model.joblib')
model = bundle['model']
history_scores = bundle['history_scores']
features = bundle['features']

# The raw inputs the app needs, with a plain-English name for messages.
INPUTS = {
    'amount': 'Amount ($)',
    'customer_typical_amount': "Customer's typical amount ($)",
    'transactions_last_hour': 'Transactions in the last hour',
    'minutes_since_previous': 'Minutes since previous transaction',
    'account_age_days': 'Account age (days)',
}
REQUIRED_COLUMNS = ['transaction_id'] + list(INPUTS)


# ==== PROTECTION 2 (failure b): know the range the model was trained on ====
@st.cache_data
def load_training_ranges():
    """Min and max of each raw input in the historical data the model learned from.
    Returns None if history.csv cannot be read, so the app can say so."""
    try:
        hist = pd.read_csv('history.csv')
        return {col: (float(hist[col].min()), float(hist[col].max())) for col in INPUTS}
    except Exception:
        return None


ranges = load_training_ranges()


def out_of_range_fields(values):
    """List of messages for every input outside the historical range."""
    if ranges is None:
        return []
    problems = []
    for col, v in values.items():
        lo, hi = ranges[col]
        if v < lo or v > hi:
            problems.append(f'{INPUTS[col]} = {v:,.2f} (past data covers {lo:,.2f} to {hi:,.2f})')
    return problems


# ==== PROTECTION 1 (failure e): check data before it reaches the model ====
def check_columns(df):
    """Names of required columns missing from an uploaded file."""
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]


def validate_row(raw):
    """Return (clean numeric values, list of problems) for one transaction."""
    values, problems = {}, []
    for col, label in INPUTS.items():
        v = pd.to_numeric(raw.get(col), errors='coerce')
        if pd.isna(v) or np.isinf(v):
            problems.append(f'{label} is missing or not a number')
        else:
            values[col] = float(v)
    if problems:
        return values, problems
    if values['amount'] <= 0:
        problems.append('Amount must be greater than 0')
    if values['customer_typical_amount'] <= 0:
        problems.append("Customer's typical amount must be greater than 0 "
                        '(the model divides by it)')
    if values['transactions_last_hour'] < 0:
        problems.append('Transactions in the last hour cannot be negative')
    if values['minutes_since_previous'] < 0:
        problems.append('Minutes since previous transaction cannot be negative')
    if values['account_age_days'] < 0:
        problems.append('Account age cannot be negative')
    return values, problems


def score(amount, typical, last_hour, gap, age):
    """Turn one transaction into the five features and return its anomaly score."""
    row = pd.DataFrame([{
        'log_amount': np.log1p(amount),
        'amount_ratio': amount / typical,
        'transactions_last_hour': last_hour,
        'log_gap': np.log1p(gap),
        'log_age': np.log1p(age),
    }])[features]
    s = -model.score_samples(row)[0]
    if not np.isfinite(s):
        raise ValueError('the model returned an invalid score')
    return s


def assess(raw):
    """Decide what happens to one transaction.
    Returns a dict with status: INVALID, UNRELIABLE, REVIEW or OK."""
    values, problems = validate_row(raw)
    if problems:
        return {'status': 'INVALID', 'reasons': problems, 'score': None}
    try:
        s = score(values['amount'], values['customer_typical_amount'],
                  values['transactions_last_hour'], values['minutes_since_previous'],
                  values['account_age_days'])
    except Exception as e:
        return {'status': 'INVALID', 'reasons': [f'Could not be scored: {e}'], 'score': None}
    outside = out_of_range_fields(values)
    if outside:
        return {'status': 'UNRELIABLE', 'reasons': outside, 'score': s}
    return {'status': 'REVIEW' if s > cutoff else 'OK', 'reasons': [], 'score': s}


# ---- sidebar: the review budget ----
st.title('Transaction Monitor')
st.write('Each new transaction is scored by Isolation Forest. '
         'If the score is above the cutoff, it goes to review.')

pct = st.sidebar.slider('Send this share of transactions to review (%)', 1, 10, 4)
cutoff = np.percentile(history_scores, 100 - pct)
st.sidebar.write(f'Score cutoff: **{cutoff:.3f}**')
st.sidebar.caption('The cutoff is set from past transactions: '
                   'a transaction scoring above it is more unusual than the top '
                   f'{pct}% of history.')
if ranges is None:
    st.sidebar.warning('**Range check unavailable.** history.csv could not be read, so the app '
                       'cannot tell whether a transaction is outside the data the model learned '
                       'from. Treat every result with extra caution and restore history.csv.')

tab1, tab2 = st.tabs(['Check one transaction', 'Live stream'])

# ---- tab 1: type in one transaction ----
with tab1:
    c1, c2 = st.columns(2)
    amount = c1.number_input('Amount ($)', min_value=1.0, value=60.0)
    typical = c1.number_input("Customer's typical amount ($)", min_value=1.0, value=50.0)
    last_hour = c1.number_input('Transactions in the last hour', min_value=0, value=1)
    gap = c2.number_input('Minutes since previous transaction', min_value=0.0, value=120.0)
    age = c2.number_input('Account age (days)', min_value=0, value=700)

    if st.button('Score this transaction'):
        result = assess({'amount': amount, 'customer_typical_amount': typical,
                         'transactions_last_hour': last_hour,
                         'minutes_since_previous': gap, 'account_age_days': age})
        s = result['score']
        if result['status'] == 'INVALID':
            st.error('**Could not score this transaction.** '
                     + '; '.join(result['reasons'])
                     + '. No result was produced. Correct the input and score again, '
                     'or send the transaction to manual review.')
        elif result['status'] == 'UNRELIABLE':
            st.warning(
                f'**Unreliable score - send to manual review.** The score ({s:.3f}) cannot be '
                'trusted because these inputs are outside anything the model saw in past '
                'transactions:\n\n- ' + '\n- '.join(result['reasons'])
                + '\n\nThe model is guessing here, so this is neither a pass nor a confirmed '
                'flag. A reviewer should check the transaction by hand. If the input was a '
                'typo, correct it and score again.')
        else:
            if result['status'] == 'REVIEW':
                st.error(f'REVIEW  (score {s:.3f}, cutoff {cutoff:.3f})')
            else:
                st.success(f'OK  (score {s:.3f}, cutoff {cutoff:.3f})')
            share = (history_scores < s).mean() * 100
            st.write(f'This is more unusual than {share:.0f}% of past transactions.')

# ---- tab 2: transactions arriving one by one ----
with tab2:
    st.write('Press the button. The app receives the new transactions one at a time '
             'and scores each one as it arrives.')
    uploaded = st.file_uploader('Optional: use a different transactions file (CSV)', type='csv')
    speed = st.select_slider('Speed', options=['Slow', 'Medium', 'Fast'], value='Medium')
    pause = {'Slow': 0.5, 'Medium': 0.15, 'Fast': 0.02}[speed]

    if st.button('Start the stream'):
        # -- file-level checks: stop before streaming if the file is unusable --
        try:
            stream = pd.read_csv(uploaded if uploaded is not None else 'new_transactions.csv')
        except Exception as e:
            st.error(f'**The transactions file could not be read** ({e}). No transactions '
                     'were scored. Check that it is a valid CSV file and try again.')
            st.stop()
        missing = check_columns(stream)
        if missing:
            st.error('**The transactions file is missing required columns:** '
                     + ', '.join(f'`{c}`' for c in missing)
                     + '. No transactions were scored, because the model needs every one of '
                     'these values. Fix the export so it includes these columns and run the '
                     'stream again.')
            st.stop()
        if stream.empty:
            st.warning('The transactions file has no rows, so there is nothing to score.')
            st.stop()

        box = st.empty()
        counts = st.empty()
        st.subheader('Sent to review')
        table = st.empty()
        st.subheader('Needs manual check (not scored or score unreliable)')
        manual_note = st.empty()
        manual_table = st.empty()
        flagged, manual = [], []

        for i, (_, r) in enumerate(stream.iterrows()):
            tid = r['transaction_id'] if pd.notna(r['transaction_id']) else f'row {i + 2}'
            result = assess(r)
            s = result['score']
            amt = pd.to_numeric(r['amount'], errors='coerce')
            amt_txt = f'${amt:.2f}' if pd.notna(amt) else 'amount missing'

            if result['status'] == 'REVIEW':
                flagged.append({'id': tid, 'amount': r['amount'],
                                'typical': r['customer_typical_amount'],
                                'last_hour': r['transactions_last_hour'],
                                'score': round(s, 3)})
                box.error(f'{tid}: {amt_txt}  ->  REVIEW (score {s:.3f})')
            elif result['status'] == 'OK':
                box.info(f'{tid}: {amt_txt}  ->  ok (score {s:.3f})')
            else:
                label = ('NOT SCORED - invalid data' if result['status'] == 'INVALID'
                         else 'UNRELIABLE SCORE - outside past data')
                manual.append({'id': tid, 'problem': label,
                               'details': '; '.join(result['reasons']),
                               'score': round(s, 3) if s is not None else None})
                box.warning(f'{tid}: {amt_txt}  ->  {label}. Sent to manual check.')

            counts.write(f'Received **{i + 1}** of {len(stream)}.  '
                         f'Sent to review: **{len(flagged)}**.  '
                         f'Needs manual check: **{len(manual)}**')
            if flagged:
                table.dataframe(pd.DataFrame(flagged), hide_index=True)
            if manual:
                manual_note.warning(
                    'These transactions were **not** given an OK. Either their data is missing '
                    'or invalid, or their values are outside anything the model learned from, '
                    'so its score cannot be trusted. Check each one by hand, and report '
                    'invalid rows to whoever owns the data feed so it can be fixed.')
                manual_table.dataframe(pd.DataFrame(manual), hide_index=True)
            time.sleep(pause)

        if not manual:
            manual_note.write('None. Every transaction had valid data within the range of '
                              'past transactions.')

        # at the end, look at the answer key (only demo data has one)
        if 'needs_review' in stream.columns:
            answer = pd.to_numeric(stream['needs_review'], errors='coerce').fillna(0)
            answer.index = stream['transaction_id']
            hits = sum(answer.get(f['id'], 0) for f in flagged)
            in_manual = sum(answer.get(m['id'], 0) for m in manual)
            st.success(f'Done. {len(flagged)} transactions were sent to review, '
                       f'and {int(hits)} of them really needed review. '
                       f'{len(manual)} went to manual check ({int(in_manual)} of them really '
                       f'needed review). In total, {int(answer.sum())} transactions needed review.')
        else:
            st.success(f'Done. {len(flagged)} transactions were sent to review and '
                       f'{len(manual)} need a manual check. (This file has no answer key, '
                       'so accuracy cannot be shown.)')
