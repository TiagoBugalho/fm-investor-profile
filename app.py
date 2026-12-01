"""
Streamlit app for the Financial Modeling project (Nova SBE).

Flow: the user answers 10 questions, the app suggests a risk profile, the user accepts it or
picks another one, and then sees the historical performance of that profile's portfolio against
its benchmark (30/70, 60/40 or 80/20), the statistics and the latest allocation.

The app does not download any data: it reads the results exported by the notebook (section F.4)
from the data/ folder. Metrics use the same formulas as the notebook (section E.3).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA_DIR = Path(__file__).parent / 'data'


def _st_version():
    try:
        return tuple(int(x) for x in st.__version__.split('.')[:2])
    except ValueError:
        return (0, 0)


# Compatibility across Streamlit versions: recent ones use width='stretch', older ones
# use_container_width=True (deprecated in recent versions). Always pass **FULL to elements.
FULL = {'width': 'stretch'} if _st_version() >= (1, 50) else {'use_container_width': True}

def L(values):
    # Plain lists in charts: plotly 6+ encodes numpy arrays as base64, which older Streamlit
    # versions cannot decode (charts showed up as straight lines 0, 1, 2, ...).
    return [None if (isinstance(v, float) and np.isnan(v)) else v for v in list(values)]


# ------------------------------------------------------------------------------------------
# Visual identity: dark background, neon accents. Chart colours were validated for a dark
# background (lightness band and colour-blind separation); the benchmark is always dashed so
# it does not rely on colour alone.
# ------------------------------------------------------------------------------------------
BG = '#0B0F1A'
PANEL = '#121829'
GRID = '#1E2740'
TEXT = '#E6EAF5'
MUTED = '#8C96B3'
C_STRAT = '#00AED0'    # cyan: strategy
C_BENCH = '#FF3EA5'    # magenta: the profile's benchmark
C_SPX = '#64B21A'      # lime: S&P 500 TR
C_ALT = '#A879FF'      # violet: alternative version / extra
C_ORANGE = '#E8780C'
NEON_CYAN = '#00F0FF'  # titles and glows only, never for data marks
NEON_PINK = '#FF2BD6'

PROFILES = ['conservative', 'moderate', 'aggressive']
PROFILE_NAME = {'conservative': 'Conservative', 'moderate': 'Moderate', 'aggressive': 'Aggressive'}
PROFILE_COLOR = {'conservative': C_STRAT, 'moderate': C_ALT, 'aggressive': C_BENCH}
PROFILE_BLURB = {
    'conservative': 'Your priority is to preserve capital. The portfolio targets the volatility of a 30/70 '
                    '(30% equities, 70% bonds), uses no leverage and puts 5% in the small-cap satellite.',
    'moderate': 'You accept moderate swings in exchange for higher returns. The portfolio targets the volatility '
                'of a 60/40, can lever the core up to 1.2× and puts 10% in the satellite.',
    'aggressive': 'You are after growth and can stomach large losses along the way. The portfolio targets the '
                  'volatility of an 80/20, can lever the core up to 1.5× and puts 20% in the satellite.',
}
BANDS = {'conservative': (10, 19), 'moderate': (20, 30), 'aggressive': (31, 40)}

ETF_INFO = {
    'SPY': ('US equities (S&P 500)', 'Equities'), 'VGK': ('European equities', 'Equities'),
    'EEM': ('Emerging-market equities', 'Equities'), 'VNQ': ('US real estate (REITs)', 'Equities'),
    'IEF': ('US Treasuries 7-10y', 'Bonds'), 'LQD': ('Investment-grade corporate bonds', 'Bonds'),
    'GLD': ('Gold', 'Real assets'), 'DBC': ('Commodities', 'Real assets'),
    'RF': ('T-bills (negative = borrowing)', 'Risk-free'),
    'SATELLITE': ('Satellite: momentum small caps', 'Satellite'),
}
CLASS_COLOR = {'Equities': C_STRAT, 'Bonds': C_ALT, 'Real assets': C_ORANGE, 'Satellite': C_BENCH,
               'Risk-free': '#5B6582'}

# ------------------------------------------------------------------------------------------
# Questionnaire (approved by the group). Each option scores 1 to 4 points in order; in questions
# 6 and 7 the safe option scores 1 and the risky option scores 4.
# ------------------------------------------------------------------------------------------
QUESTIONS = [
    ('Part 1 · Self-assessment', 'How would you describe yourself as an investor?',
     [('I only want to preserve my capital', 1), ('I accept small losses', 2),
      ('I accept moderate losses for higher returns', 3), ('I seek the highest possible return', 4)]),
    ('Part 1 · Self-assessment', 'How much investing experience do you have?',
     [('None', 1), ('Savings and deposits', 2), ('Funds or ETFs', 3), ('Stocks and other products', 4)]),
    ('Part 1 · Self-assessment', 'What is your investment horizon?',
     [('Less than 2 years', 1), ('2 to 5 years', 2), ('5 to 10 years', 3), ('More than 10 years', 4)]),
    ('Part 1 · Self-assessment', 'What share of your total savings is this portfolio?',
     [('More than 75%', 1), ('50% to 75%', 2), ('25% to 50%', 3), ('Less than 25%', 4)]),
    ('Part 1 · Self-assessment', 'How stable is your income?',
     [('Unstable', 1), ('Somewhat uncertain', 2), ('Stable', 3), ('Very stable, with an emergency fund', 4)]),
    ('Part 2 · Gains and losses', 'Which do you prefer?',
     [('A sure gain of €500', 1), ('A 50% chance of gaining €1,100 and a 50% chance of gaining nothing', 4)]),
    ('Part 2 · Gains and losses', 'And now, which do you prefer?',
     [('A sure loss of €500', 1), ('A 50% chance of losing €1,100 and a 50% chance of losing nothing', 4)]),
    ('Part 2 · Gains and losses', 'Your portfolio falls 20% in 3 months. What do you do?',
     [('Sell everything', 1), ('Sell half', 2), ('Hold', 3), ('Buy more', 4)]),
    ('Part 2 · Gains and losses', 'Your portfolio rises 30% in a year. What do you do?',
     [('Take all the profit', 1), ('Take half the profit', 2), ('Hold', 3), ('Add to the position', 4)]),
    ('Part 2 · Gains and losses', 'Which portfolio do you prefer (worst and best possible year)?',
     [('A: −3% to +6%', 1), ('B: −12% to +16%', 2), ('C: −25% to +30%', 3), ('D: −40% to +50%', 4)]),
]


def profile_from_score(score):
    for p, (lo, hi) in BANDS.items():
        if lo <= score <= hi:
            return p
    return 'moderate'


# ------------------------------------------------------------------------------------------
# Data and metrics (same formulas as the notebook, E.3; monthly log returns)
# ------------------------------------------------------------------------------------------
@st.cache_data
def load_data():
    returns = pd.read_csv(DATA_DIR / 'returns.csv', index_col=0, parse_dates=True)
    turnover = pd.read_csv(DATA_DIR / 'turnover.csv', index_col=0, parse_dates=True)
    weights = pd.read_csv(DATA_DIR / 'weights_history.csv', parse_dates=['date'])
    allocation = pd.read_csv(DATA_DIR / 'allocation.csv', index_col=0)
    with open(DATA_DIR / 'meta.json', encoding='utf-8') as f:
        meta = json.load(f)
    return returns, turnover, weights, allocation, meta


def satellite_keys(returns):
    # Column suffixes of the two satellite versions. The notebook exports 'fixo'/'adaptativo';
    # 'fixed'/'adaptive' are also accepted in case the notebook's labels are translated.
    cols = ' '.join(returns.columns)
    base = 'fixed' if '_fixed' in cols else 'fixo'
    adaptive = 'adaptive' if '_adaptive' in cols else 'adaptativo'
    return {'6-1 momentum, fixed (base case)': base, 'Adaptive window': adaptive}


def wealth_index(r):
    w = np.exp(r.cumsum())
    start = pd.Series([1.0], index=[r.index[0] - pd.DateOffset(months=1)])
    return pd.concat([start, w])


def max_drawdown(r):
    w = wealth_index(r)
    return (w / w.cummax() - 1).min()


def metrics(r, rb, rf):
    ex, ex_b, active = r - rf, rb - rf, r - rb
    beta = ex.cov(ex_b) / ex_b.var()
    return {
        'Annual return': 12 * r.mean(),
        'Annual volatility': np.sqrt(12) * r.std(),
        'Sharpe': 12 * ex.mean() / (np.sqrt(12) * ex.std()),
        'Information ratio': 12 * active.mean() / (np.sqrt(12) * active.std()) if active.std() > 0 else np.nan,
        'Annual alpha': 12 * (ex.mean() - beta * ex_b.mean()),
        'Beta': beta,
        'Max drawdown': max_drawdown(r),
        'Cumulative return': np.exp(r.sum()) - 1,
    }


def pct(x, d=1):
    return '—' if pd.isna(x) else f'{x * 100:.{d}f}%'


def num(x, d=2):
    return '—' if pd.isna(x) else f'{x:.{d}f}'


def eur(x):
    return ('−' if x < 0 else '') + f'€{abs(x):,.0f}'


def bench_label(meta, profile):
    w = meta.get('benchmark_weights', {}).get(profile, [0.6, 0.4])
    return f'Benchmark {int(round(100 * w[0]))}/{int(round(100 * w[1]))}'


# ------------------------------------------------------------------------------------------
# Style
# ------------------------------------------------------------------------------------------
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');
html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
.stApp {{
  background: radial-gradient(1200px 600px at 10% -10%, rgba(0,240,255,0.08), transparent 60%),
              radial-gradient(900px 500px at 110% 10%, rgba(255,43,214,0.07), transparent 60%), {BG};
}}
section[data-testid="stSidebar"] {{ background: #0E1322; border-right: 1px solid {GRID}; }}
h1, h2, h3 {{ letter-spacing: -0.02em; }}
.hero-title {{
  font-size: 2.5rem; font-weight: 700; line-height: 1.1; margin: 0.2rem 0 0.4rem 0;
  background: linear-gradient(90deg, {NEON_CYAN}, {NEON_PINK});
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}}
.hero-sub {{ color: {MUTED}; font-size: 1.05rem; max-width: 60rem; }}
.eyebrow {{ color: {NEON_CYAN}; font-family: 'JetBrains Mono', monospace; font-size: 0.78rem;
  letter-spacing: 0.14em; text-transform: uppercase; }}
.card {{
  background: linear-gradient(180deg, rgba(255,255,255,0.03), rgba(255,255,255,0.01)), {PANEL};
  border: 1px solid {GRID}; border-radius: 16px; padding: 1.1rem 1.3rem; margin-bottom: 0.8rem;
}}
.kpi {{ height: 168px; display: flex; flex-direction: column; overflow: hidden; box-sizing: border-box; }}
.kpi.short {{ height: 118px; }}
.kpi .kpi-label {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-height: 1.2em; }}
.kpi .kpi-value {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.kpi .kpi-delta {{ display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }}
.glow {{ box-shadow: 0 0 0 1px rgba(0,240,255,0.25), 0 0 32px rgba(0,240,255,0.10); }}
.kpi-label {{ color: {MUTED}; font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.06em; }}
.kpi-value {{ color: {TEXT}; font-size: 1.75rem; font-weight: 700; margin-top: 0.15rem; }}
.kpi-delta {{ color: {MUTED}; font-size: 0.82rem; margin-top: 0.1rem; }}
.kpi-delta b.up {{ color: #4ADE80; }} .kpi-delta b.down {{ color: #FB7185; }}
.profile-badge {{ display: inline-block; padding: 0.3rem 0.9rem; border-radius: 999px; font-weight: 700;
  font-size: 1.6rem; border: 1px solid currentColor; box-shadow: 0 0 24px currentColor inset, 0 0 18px currentColor; }}
.scorebar {{ position: relative; height: 12px; border-radius: 999px; margin: 1.2rem 0 0.4rem 0;
  background: linear-gradient(90deg, {C_STRAT} 0%, {C_STRAT} 33%, {C_ALT} 33%, {C_ALT} 70%, {C_BENCH} 70%); opacity: 0.9; }}
.scorebar .pin {{ position: absolute; top: -7px; width: 4px; height: 26px; background: #fff; border-radius: 2px;
  box-shadow: 0 0 12px #fff; }}
.scale {{ display: flex; justify-content: space-between; color: {MUTED}; font-size: 0.8rem; }}
.warn {{ background: rgba(232,120,12,0.12); border: 1px solid {C_ORANGE}; color: #FFD7B0; border-radius: 12px;
  padding: 0.7rem 1rem; margin-bottom: 1rem; font-weight: 500; }}
.small {{ color: {MUTED}; font-size: 0.85rem; }}
div.stButton > button {{ border-radius: 10px; border: 1px solid {GRID}; font-weight: 600; }}
div.stButton > button[kind="primary"] {{ background: linear-gradient(90deg, #00B8D9, #C026D3); border: none; color: white; }}
div[data-testid="stForm"] {{ border: 1px solid {GRID}; border-radius: 16px; background: {PANEL}; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 0.4rem; }}
.stTabs [data-baseweb="tab"] {{ background: {PANEL}; border-radius: 10px 10px 0 0; padding: 0.5rem 1rem; }}
</style>
"""


def kpi(label, value, delta_html=''):
    cls = 'card kpi' if delta_html else 'card kpi short'   # every box in a row has the same size
    return (f'<div class="{cls}"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
            f'<div class="kpi-delta">{delta_html}</div></div>')


def vs(a, b, fmt, higher_is_better=True, name='benchmark'):
    if pd.isna(a) or pd.isna(b):
        return ''
    good = (a >= b) if higher_is_better else (a <= b)
    cls = 'up' if good else 'down'
    arrow = '▲' if a >= b else '▼'
    return f'<b class="{cls}">{arrow}</b> {name}: {fmt(b)}'


def base_layout(fig, height=420, yfmt=None, ytitle=None):
    fig.update_layout(
        height=height, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Inter, sans-serif', color=TEXT, size=13),
        margin=dict(l=10, r=10, t=30, b=10), hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0, bgcolor='rgba(0,0,0,0)'),
        hoverlabel=dict(bgcolor=PANEL, bordercolor=GRID, font_color=TEXT),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED), tickformat=yfmt,
                     title=dict(text=ytitle, font=dict(color=MUTED)))
    return fig


# ------------------------------------------------------------------------------------------
# Screens
# ------------------------------------------------------------------------------------------
def header():
    st.markdown('<div class="eyebrow">Financial Modeling · Nova SBE</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">What kind of investor are you?</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Answer 10 questions. We suggest a profile, you decide, and we show how that '
                "profile's portfolio has performed since 2011 against its benchmark.</div>", unsafe_allow_html=True)
    st.write('')


def screen_quiz():
    header()
    with st.form('quiz'):
        answers = []
        section = None
        for i, (sec, q, opts) in enumerate(QUESTIONS):
            if sec != section:
                st.markdown(f'#### {sec}')
                section = sec
            choice = st.radio(f'**{i + 1}.** {q}', [o[0] for o in opts], index=None, key=f'q{i}')
            answers.append(dict(opts).get(choice) if choice else None)
        submitted = st.form_submit_button('See my profile  →', type='primary', **FULL)
    if submitted:
        missing = [str(i + 1) for i, a in enumerate(answers) if a is None]
        if missing:
            st.error(f'Please answer question(s) {", ".join(missing)}.')
            return
        st.session_state.score = int(sum(answers))
        st.session_state.suggested = profile_from_score(st.session_state.score)
        st.session_state.step = 'suggest'
        st.rerun()


def screen_suggest():
    score, p = st.session_state.score, st.session_state.suggested
    st.markdown('<div class="eyebrow">Questionnaire result</div>', unsafe_allow_html=True)
    left, right = st.columns([3, 2], gap='large')
    with left:
        st.markdown(
            f'<div class="card glow"><div class="small">The profile we suggest for you is</div>'
            f'<div style="margin:0.6rem 0 0.8rem 0"><span class="profile-badge" style="color:{PROFILE_COLOR[p]}">'
            f'{PROFILE_NAME[p]}</span></div>'
            f'<div style="color:{TEXT}">{PROFILE_BLURB[p]}</div>'
            f'<div class="scorebar"><div class="pin" style="left:calc({(score - 10) / 30 * 100:.1f}% - 2px)"></div></div>'
            f'<div class="scale"><span>10 · Conservative</span><span>20 · Moderate</span><span>31 · Aggressive · 40</span></div>'
            f'<div class="small" style="margin-top:0.7rem">Your score: <b style="color:{TEXT}">{score} / 40</b> '
            f'(10-19 conservative, 20-30 moderate, 31-40 aggressive).</div></div>',
            unsafe_allow_html=True)
    with right:
        st.markdown('#### Do you agree with this profile?')
        st.write('The suggestion comes from your answers, but the final decision is yours.')
        if st.button(f'Yes, I will go with {PROFILE_NAME[p]}', type='primary', **FULL):
            st.session_state.final = p
            st.session_state.changed = False
            st.session_state.step = 'dashboard'
            st.rerun()
        st.write('')
        others = [x for x in PROFILES if x != p]
        alt_label = st.radio('No, I prefer another profile:', [PROFILE_NAME[x] for x in others], index=None)
        alt = {PROFILE_NAME[x]: x for x in others}.get(alt_label)
        if st.button('Choose this profile', disabled=alt is None, **FULL):
            st.session_state.final = alt
            st.session_state.changed = True
            st.session_state.step = 'dashboard'
            st.rerun()
        if st.button('← Retake the questionnaire', **FULL):
            reset()


def screen_dashboard(returns, turnover, weights, allocation, meta):
    p = st.session_state.final
    sug = st.session_state.get('suggested')
    st.markdown('<div class="eyebrow">Your portfolio</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="hero-title">{PROFILE_NAME[p]} profile</div>', unsafe_allow_html=True)
    note = ''
    if sug and st.session_state.get('changed'):
        note = (f' We suggested {PROFILE_NAME[sug]} (score {st.session_state.score}), '
                f'but you chose {PROFILE_NAME[p]}.')
    st.markdown(f'<div class="hero-sub">{PROFILE_BLURB[p]}{note}</div>', unsafe_allow_html=True)
    st.write('')

    # --- controls in a single row, above the charts ---
    test_start = pd.Timestamp(meta.get('test_start', '2019-01-01'))
    first, last = returns.index[0], returns.index[-1]
    periods = {f'{first.year}-{last.year} (full)': (first, last + pd.offsets.MonthBegin(1)),
               f'{first.year}-{test_start.year - 1}': (first, test_start),
               f'{test_start.year}-{last.year}': (test_start, last + pd.offsets.MonthBegin(1))}
    c1, c2, c3 = st.columns([2, 2, 2])
    period = c1.radio('Period', list(periods), horizontal=True)
    versions = satellite_keys(returns)
    version = versions[c2.radio('Satellite', list(versions), horizontal=True)]
    show_spx = c3.toggle('Show S&P 500 TR', value=True)
    log_y = c3.toggle('Log scale', value=False)

    start, end = periods[period]
    sel = (returns.index >= start) & (returns.index < end)
    R = returns.loc[sel]
    r, rb, rf, spx = R[f'strat_{p}_{version}'], R[f'bench_{p}'], R['rf'], R['sp500tr']
    m, mb, ms = metrics(r, rb, rf), metrics(rb, rb, rf), metrics(spx, rb, rf)
    t = turnover.loc[sel, f'{p}_{version}']
    blabel = bench_label(meta, p)

    # --- KPIs ---
    k = st.columns(6)
    k[0].markdown(kpi('Annual return', pct(m['Annual return']), vs(m['Annual return'], mb['Annual return'], pct, name=blabel)), unsafe_allow_html=True)
    k[1].markdown(kpi('Volatility', pct(m['Annual volatility']), vs(m['Annual volatility'], mb['Annual volatility'], pct, False, blabel)), unsafe_allow_html=True)
    k[2].markdown(kpi('Sharpe', num(m['Sharpe']), vs(m['Sharpe'], mb['Sharpe'], num, name=blabel)), unsafe_allow_html=True)
    k[3].markdown(kpi('Info. ratio', num(m['Information ratio']), f'vs {blabel.lower()}'), unsafe_allow_html=True)
    k[4].markdown(kpi('Max drawdown', pct(m['Max drawdown']), vs(m['Max drawdown'], mb['Max drawdown'], pct, name=blabel)), unsafe_allow_html=True)
    k[5].markdown(kpi('Turnover', pct(t.mean()), f'per month · ≈ {num(12 * t.mean(), 1)}× the portfolio per year'), unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(['📈  Performance', '📊  Statistics', '🧩  Current allocation', '⚖️  Compare profiles'])

    with tab1:
        series = [('Strategy', r, C_STRAT, 'solid'), (blabel, rb, C_BENCH, 'dash')]
        if show_spx:
            series.append(('S&P 500 TR', spx, C_SPX, 'dot'))
        fig = go.Figure()
        for name, s, color, dash in series:
            w = wealth_index(s)
            fig.add_trace(go.Scatter(x=L(w.index), y=L(w), name=name, mode='lines',
                                     line=dict(color=color, width=2.4 if name == 'Strategy' else 2, dash=dash),
                                     hovertemplate='€%{y:.2f}<extra>' + name + '</extra>'))
            fig.add_annotation(x=w.index[-1], y=w.values[-1], text=f' {w.values[-1]:.2f}', showarrow=False,
                               xanchor='left', font=dict(color=TEXT, size=12))
        base_layout(fig, 440, ytitle='Value of €1 invested')
        if log_y:
            fig.update_yaxes(type='log')
        st.markdown('##### Value of €1 invested')
        st.plotly_chart(fig, **FULL, config={'displayModeBar': False})

        a, b = st.columns(2)
        with a:
            st.markdown('##### Drawdown (fall from the previous peak)')
            fig = go.Figure()
            for name, s, color, dash in series[:2]:
                w = wealth_index(s)
                dd = w / w.cummax() - 1
                fig.add_trace(go.Scatter(x=L(dd.index), y=L(dd), name=name, mode='lines',
                                         line=dict(color=color, width=2, dash=dash),
                                         fill='tozeroy' if name == 'Strategy' else None,
                                         fillcolor='rgba(0,174,208,0.12)',
                                         hovertemplate='%{y:.1%}<extra>' + name + '</extra>'))
            st.plotly_chart(base_layout(fig, 320, yfmt='.0%'), **FULL, config={'displayModeBar': False})
        with b:
            st.markdown('##### Calendar-year returns')
            yr = pd.DataFrame({'Strategy': r, blabel: rb}).groupby(r.index.year).sum().apply(np.exp) - 1
            fig = go.Figure()
            for name, color in [('Strategy', C_STRAT), (blabel, C_BENCH)]:
                fig.add_trace(go.Bar(x=L(yr.index), y=L(yr[name]), name=name, marker_color=color,
                                     marker_line=dict(color=BG, width=2),
                                     hovertemplate='%{y:.1%}<extra>' + name + '</extra>'))
            fig.update_layout(barmode='group', bargap=0.25)
            st.plotly_chart(base_layout(fig, 320, yfmt='.0%'), **FULL, config={'displayModeBar': False})
        st.caption('Monthly returns, no transaction costs, each decision using data up to the close of the previous '
                   'month. Past performance does not guarantee future results.')

    with tab2:
        rows = {'Strategy': m, blabel: mb, 'S&P 500 TR': ms}
        tbl = pd.DataFrame(rows).T
        fmt = {c: pct for c in ['Annual return', 'Annual volatility', 'Annual alpha', 'Max drawdown', 'Cumulative return']}
        fmt.update({'Sharpe': num, 'Information ratio': num, 'Beta': num})
        shown = tbl.copy().astype(object)
        for c, f in fmt.items():
            shown[c] = tbl[c].map(f)
        shown['Monthly turnover'] = [pct(t.mean()), '—', '—']
        st.markdown(f'##### Statistics, {period}')
        st.dataframe(shown.T, **FULL)
        st.markdown(
            "<div class=\"small\">Alpha, beta and information ratio are measured against the profile's benchmark. "
            'Annual return = 12 × mean monthly log return; volatility = √12 × standard deviation; '
            'Sharpe = return in excess of T-bills ÷ volatility of that excess; information ratio = active return ÷ '
            'tracking error (above ~0.5 is good); turnover = half the sum of absolute weight changes.</div>',
            unsafe_allow_html=True)

        st.markdown('##### Sharpe ratio in the two sub-periods')
        names = list(periods)[1:]
        fig = go.Figure()
        for label, col, color in [('Strategy', f'strat_{p}_{version}', C_STRAT), (blabel, f'bench_{p}', C_BENCH),
                                  ('S&P 500 TR', 'sp500tr', C_SPX)]:
            vals = []
            for nm in names:
                s0, e0 = periods[nm]
                Q = returns.loc[(returns.index >= s0) & (returns.index < e0)]
                vals.append(metrics(Q[col], Q[f'bench_{p}'], Q['rf'])['Sharpe'])
            fig.add_trace(go.Bar(x=names, y=vals, name=label, marker_color=color, marker_line=dict(color=BG, width=2),
                                 text=[num(v) for v in vals], textposition='outside', textfont=dict(color=TEXT),
                                 hovertemplate='%{y:.2f}<extra>' + label + '</extra>'))
        fig.update_layout(barmode='group', bargap=0.3)
        st.plotly_chart(base_layout(fig, 320), **FULL, config={'displayModeBar': False})

    with tab3:
        alloc_month = pd.Timestamp(meta.get('allocation_month', '2026-11-01'))
        a = allocation[p]
        st.markdown(f'##### Proposed portfolio for {alloc_month:%m/%Y} (data up to the end of the previous month)')
        macro = meta.get('macro')                      # optional: only shown if the notebook exports macro rules
        if macro:
            flags = [('High inflation (bonds ≤ 30%)', macro.get('high_inflation')),
                     ('Inverted yield curve (equities ≤ 40%)', macro.get('inverted_curve'))]
            st.markdown('Macro rules: ' + ' · '.join(f'{"🟢 active" if v else "⚪ inactive"}: {n}' for n, v in flags))
        c1, c2 = st.columns([2, 3], gap='large')
        with c1:
            by_class = a.groupby(a.index.map(lambda i: ETF_INFO[i][1])).sum()
            pos = by_class[by_class > 1e-6]
            fig = go.Figure(go.Pie(labels=L(pos.index), values=L(pos), hole=0.62, sort=False,
                                   marker=dict(colors=[CLASS_COLOR[c] for c in pos.index], line=dict(color=BG, width=3)),
                                   textinfo='label+percent', textfont=dict(color=TEXT),
                                   hovertemplate='%{label}: %{value:.1%}<extra></extra>'))
            lev = a.get('RF', 0)
            centre = 'Risky exposure (levered)' if lev < -1e-6 else 'Risky exposure'
            fig.add_annotation(text=f'<b>{pct(1 - lev, 0)}</b><br><span style="font-size:12px">{centre}</span>',
                               showarrow=False, font=dict(size=22, color=TEXT))
            base_layout(fig, 360).update_layout(showlegend=False, hovermode=False)
            st.plotly_chart(fig, **FULL, config={'displayModeBar': False})
            if lev < -1e-6:
                st.markdown(f'<div class="small">The negative T-bill weight ({pct(lev)}) is the borrowing that takes the '
                            f'core to its target volatility; it costs the T-bill rate + 1.5% a year. The chart only '
                            f'shows the positive parts.</div>', unsafe_allow_html=True)
        with c2:
            core = a.drop(['RF', 'SATELLITE'])
            fig = go.Figure(go.Bar(y=[f'{i} · {ETF_INFO[i][0]}' for i in core.index], x=L(core), orientation='h',
                                   marker_color=[CLASS_COLOR[ETF_INFO[i][1]] for i in core.index],
                                   marker_line=dict(color=BG, width=2),
                                   text=[pct(v) for v in core.values], textposition='outside', textfont=dict(color=TEXT),
                                   hovertemplate='%{y}: %{x:.1%}<extra></extra>'))
            base_layout(fig, 360, yfmt=None).update_layout(hovermode='closest', showlegend=False)
            fig.update_xaxes(tickformat='.0%', gridcolor=GRID, showgrid=True, range=[0, max(core.max(), 0.01) * 1.25])
            fig.update_yaxes(autorange='reversed', gridcolor='rgba(0,0,0,0)')
            st.markdown('**Core by ETF** (weight in the total portfolio)')
            st.plotly_chart(fig, **FULL, config={'displayModeBar': False})

        t1 = pd.DataFrame({'Component': [ETF_INFO[i][0] for i in a.index], 'Ticker': a.index,
                           'Class': [ETF_INFO[i][1] for i in a.index], 'Weight': [pct(v) for v in a.values]})
        s1, s2, s3 = st.columns(3)
        s1.markdown(kpi('Core (ETFs)', pct(core.sum())), unsafe_allow_html=True)
        s2.markdown(kpi('Satellite', pct(a['SATELLITE'])), unsafe_allow_html=True)
        s3.markdown(kpi('Risk-free (T-bills)', pct(a['RF'])), unsafe_allow_html=True)
        stocks = meta.get('satellite_stocks', [])
        if stocks:
            st.markdown(f'**Satellite stocks** ({len(stocks)}, equally weighted): ' + ', '.join(f'`{s}`' for s in stocks))
        with st.expander('Allocation table'):
            st.dataframe(t1, hide_index=True, **FULL)

        st.markdown('##### How the allocation changed over time')
        W = weights[weights['profile'] == p].pivot(index='date', columns='item', values='weight').fillna(0)
        W['Risk-free'] = W.pop('RF').clip(lower=0) if 'RF' in W else 0
        grouped = pd.DataFrame({c: W[[i for i in W.columns if i in ETF_INFO and ETF_INFO[i][1] == c]].sum(axis=1)
                                for c in ['Equities', 'Bonds', 'Real assets']})
        grouped['Satellite'] = W.get('SATELLITE', 0)
        grouped['Risk-free'] = W['Risk-free']
        fig = go.Figure()
        for c in grouped.columns:
            fig.add_trace(go.Scatter(x=L(grouped.index), y=L(grouped[c]), name=c, mode='lines', stackgroup='one',
                                     line=dict(width=0.5, color=CLASS_COLOR[c]),
                                     hovertemplate='%{y:.1%}<extra>' + c + '</extra>'))
        st.plotly_chart(base_layout(fig, 340, yfmt='.0%'), **FULL, config={'displayModeBar': False})
        st.caption('Weights in the total portfolio at the start of each month. Above 100% = part of the core is '
                   'financed with borrowing.')

        simulator(returns, p, version, blabel)

    with tab4:
        st.markdown(f'##### The three profiles, {period}')
        rows = []
        for q in PROFILES:
            mq = metrics(R[f'strat_{q}_{version}'], R[f'bench_{q}'], R['rf'])
            mbq = metrics(R[f'bench_{q}'], R[f'bench_{q}'], R['rf'])
            rows.append({'Profile': PROFILE_NAME[q] + (' ◀ yours' if q == p else ''),
                         'Benchmark': bench_label(meta, q).split(' ')[1],
                         'Annual return': pct(mq['Annual return']), 'Benchmark return': pct(mbq['Annual return']),
                         'Volatility': pct(mq['Annual volatility']), 'Sharpe': num(mq['Sharpe']),
                         'Benchmark Sharpe': num(mbq['Sharpe']), 'Information ratio': num(mq['Information ratio']),
                         'Max drawdown': pct(mq['Max drawdown']),
                         'Monthly turnover': pct(turnover.loc[sel, f'{q}_{version}'].mean())})
        st.dataframe(pd.DataFrame(rows), hide_index=True, **FULL)
        fig = go.Figure()
        for q in PROFILES:
            w = wealth_index(R[f'strat_{q}_{version}'])
            fig.add_trace(go.Scatter(x=L(w.index), y=L(w), name=PROFILE_NAME[q], mode='lines',
                                     line=dict(color=PROFILE_COLOR[q], width=3 if q == p else 1.6),
                                     opacity=1 if q == p else 0.7,
                                     hovertemplate='€%{y:.2f}<extra>' + PROFILE_NAME[q] + '</extra>'))
        st.plotly_chart(base_layout(fig, 360, ytitle='Value of €1 invested'), **FULL,
                        config={'displayModeBar': False})
        st.markdown('Switch profile:')
        cols = st.columns(3)
        for i, q in enumerate(PROFILES):
            if cols[i].button(PROFILE_NAME[q], disabled=(q == p), **FULL, key=f'switch_{q}'):
                st.session_state.final = q
                st.session_state.changed = q != sug
                st.rerun()


def simulator(returns, p, version, blabel):
    # "What if I had invested?": uses only the historical returns already exported (data/returns.csv)
    st.markdown('##### Simulator: what if you had invested in the past?')
    months = list(returns.index)
    labels = [f'{d:%m/%Y}' for d in months]
    last = months[-1]
    c1, c2 = st.columns([1, 2], gap='large')
    amount = c1.number_input('Amount invested (€)', min_value=100, max_value=10_000_000, value=10_000, step=500)
    start_label = c2.select_slider('Invested at the start of', options=labels[:-1], value=labels[0])
    start = months[labels.index(start_label)]
    sel = returns.index >= start
    series = [('Strategy', returns.loc[sel, f'strat_{p}_{version}'], C_STRAT, 'solid'),
              (blabel, returns.loc[sel, f'bench_{p}'], C_BENCH, 'dash')]
    end_label = f'{last:%m/%Y}'
    n_years = sel.sum() / 12
    res = {}
    for name, r, _, _ in series:
        final = amount * np.exp(r.sum())
        res[name] = (final, final - amount, final / amount - 1, (final / amount) ** (1 / n_years) - 1)
    fs, gs, ps, cs = res['Strategy']
    fb, gb, pb, cb = res[blabel]
    k = st.columns(4)
    k[0].markdown(kpi(f'Value at end of {end_label}', eur(fs), vs(fs, fb, eur, name=blabel)), unsafe_allow_html=True)
    k[1].markdown(kpi('Gain in €', ('+' if gs >= 0 else '') + eur(gs), vs(gs, gb, eur, name=blabel)), unsafe_allow_html=True)
    k[2].markdown(kpi('Gain in %', ('+' if ps >= 0 else '') + pct(ps), vs(ps, pb, pct, name=blabel)), unsafe_allow_html=True)
    k[3].markdown(kpi('Annual return', pct(cs), f'over {num(n_years, 1)} years · {blabel}: {pct(cb)}'), unsafe_allow_html=True)
    fig = go.Figure()
    for name, r, color, dash in series:
        w = amount * wealth_index(r)
        fig.add_trace(go.Scatter(x=L(w.index), y=L(w), name=name, mode='lines',
                                 line=dict(color=color, width=2.4 if name == 'Strategy' else 2, dash=dash),
                                 hovertemplate='€%{y:,.0f}<extra>' + name + '</extra>'))
    fig.add_hline(y=amount, line=dict(color=MUTED, width=1, dash='dot'))
    base_layout(fig, 340, ytitle='Portfolio value (€)')
    fig.update_yaxes(tickformat=',.0f', tickprefix='€', rangemode='normal')
    st.plotly_chart(fig, **FULL, config={'displayModeBar': False})
    st.caption(f"Simulation using the backtest's historical monthly returns, from the start of {start_label} to the "
               f'end of {end_label}, with no transaction costs or taxes. The dotted line is the amount invested. '
               'Past performance does not guarantee future results.')


def reset():
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()


def sidebar(meta):
    with st.sidebar:
        st.markdown('<div class="eyebrow">Steps</div>', unsafe_allow_html=True)
        step = st.session_state.step
        steps = [('quiz', '1 · Questionnaire'), ('suggest', '2 · Suggested profile'), ('dashboard', '3 · Your portfolio')]
        order = [s for s, _ in steps]
        for s, label in steps:
            done = order.index(s) < order.index(step)
            cur = s == step
            color = NEON_CYAN if cur else (TEXT if done else MUTED)
            mark = '●' if cur else ('✓' if done else '○')
            st.markdown(f'<div style="color:{color};margin:0.25rem 0">{mark} {label}</div>', unsafe_allow_html=True)
        st.write('')
        if step != 'quiz' and st.button('Start over', **FULL):
            reset()
        st.divider()
        st.markdown('<div class="eyebrow">The strategy</div>', unsafe_allow_html=True)
        macro_txt = ' with 2 macro rules (inflation, yield curve)' if meta.get('macro') else ''
        st.markdown(
            '<div class="small"><b>Core:</b> 8 ETFs, Markowitz tangency portfolio (60 months, shrunk means, '
            f'max 40% per ETF){macro_txt}.<br><br>'
            "<b>Profile:</b> mixed with T-bills up to the benchmark's volatility (capital market line).<br><br>"
            '<b>Satellite:</b> the 10 S&P 600 small caps with the strongest 6-1 momentum.</div>', unsafe_allow_html=True)
        st.divider()
        st.markdown(f'<div class="small">Data up to {pd.Timestamp(meta["last_return_month"]):%m/%Y} · '
                    f'exported on {meta.get("generated_at", "?")}.<br>This is not financial advice.</div>',
                    unsafe_allow_html=True)


def main():
    st.set_page_config(page_title='Investor profile · Financial Modeling', page_icon='📈', layout='wide')
    st.markdown(CSS, unsafe_allow_html=True)
    try:
        returns, turnover, weights, allocation, meta = load_data()
    except FileNotFoundError as e:
        st.error(f'The app data is missing from data/ ({e.filename}). See the README: run cell F.4 of the notebook.')
        st.stop()
    if meta.get('synthetic'):
        st.markdown('<div class="warn">⚠️ SYNTHETIC TEST DATA: these numbers are not backtest results. '
                    'Replace the data/ folder with the files exported by the notebook (cell F.4).</div>',
                    unsafe_allow_html=True)
    st.session_state.setdefault('step', 'quiz')
    sidebar(meta)
    if st.session_state.step == 'quiz':
        screen_quiz()
    elif st.session_state.step == 'suggest':
        screen_suggest()
    else:
        screen_dashboard(returns, turnover, weights, allocation, meta)


if __name__ == '__main__':
    main()
