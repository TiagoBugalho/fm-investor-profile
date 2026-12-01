# ===== F.4 Export of the results for the Streamlit app =====
# Copy of notebook cell F.4 (after F.3), with comments in English. Runs at the end of the notebook.
# The code is identical to the notebook cell; only the comments and messages are translated.
import os, json, shutil                                        # NOT COVERED IN CLASS: os/json/shutil to write files

EXPORT_DIR = 'app_data'                                        # in Colab this is /content/app_data
os.makedirs(EXPORT_DIR, exist_ok=True)

# 1) monthly log returns: strategies (2 satellite versions), benchmarks, S&P 500 TR and rf
out = pd.DataFrame(index=hold_months)
for profile in PROFILES:
    out[f'bench_{profile}'] = benchmark_rets[profile]
    for version in ['fixo', 'adaptativo']:
        out[f'strat_{profile}_{version}'] = strategy_rets[f'{profile} ({version})']
out['sp500tr'] = benchmark_rets['S&P 500 TR']
out['rf'] = rf_hold.loc[hold_months]
out.index.name = 'date'
out.to_csv(f'{EXPORT_DIR}/returns.csv')

# 2) monthly turnover of each strategy
turn = strategy_turnover.copy()
turn.columns = [c.replace(' (', '_').replace(')', '') for c in turn.columns]   # 'moderate (fixo)' -> 'moderate_fixo'
turn.index.name = 'date'
turn.to_csv(f'{EXPORT_DIR}/turnover.csv')

# 3) weight history of the total portfolio: (1 - satellite) x core (ETFs + RF) + satellite
rows = []
for profile in PROFILES:
    s = SATELLITE_SIZE[profile]
    w = (1 - s) * core_weights[profile][CORE_ETFS + ['RF']].fillna(0)
    w['SATELLITE'] = s
    long = w.stack().reset_index()                             # NOT COVERED IN CLASS: stack turns the table into long format
    long.columns = ['date', 'item', 'weight']
    long['profile'] = profile
    rows.append(long)
pd.concat(rows)[['date', 'profile', 'item', 'weight']].to_csv(f'{EXPORT_DIR}/weights_history.csv', index=False)

# 4) proposed allocation (F.3), with short row names
alloc = allocation.copy()
alloc.index = CORE_ETFS + ['RF', 'SATELLITE']
alloc.index.name = 'item'
alloc.to_csv(f'{EXPORT_DIR}/allocation.csv')

# 5) metadata: dates, satellite stocks (and active macro rules, if any)
meta = {
    'synthetic': False,
    'note': 'Results exported from the notebook (section F.4).',
    'generated_at': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M'),
    'backtest_start': BACKTEST_START,
    'test_start': TEST_START,
    'last_return_month': hold_months[-1].strftime('%Y-%m-%d'),
    'allocation_month': END_DATE,
    'satellite_stocks': list(sat_now[sat_now > 0].index),
    'satellite_size': SATELLITE_SIZE,
    'benchmark_weights': {p: list(BENCHMARK_WEIGHTS[p]) for p in PROFILES},
    'leverage_cap': LEVERAGE_CAP,
}
if 'caps_now' in globals():                                    # only if the notebook has macro rules (F.3)
    meta['macro'] = {'high_inflation': bool(caps_now['bonds'] < CLASS_CAPS_BASE['bonds']),
                     'inverted_curve': bool(caps_now['equity'] < CLASS_CAPS_BASE['equity'])}
with open(f'{EXPORT_DIR}/meta.json', 'w', encoding='utf-8') as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

shutil.make_archive('app_data', 'zip', EXPORT_DIR)            # app_data.zip to download everything at once
print('Exported files:', sorted(os.listdir(EXPORT_DIR)))
try:
    from google.colab import files                             # only exists in Colab: downloads the zip automatically
    files.download('app_data.zip')
except ImportError:
    print('Outside Colab: copy the app_data/ folder to the data/ folder of the repository.')
