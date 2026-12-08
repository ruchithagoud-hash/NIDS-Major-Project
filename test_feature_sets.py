"""Checks for the THREE-class (Normal, DOS, PROBE) app: label mapping, feature order/encoding, genuine predictions of
all six models (LR and RF on 11, 16 and 19 features), the web form, JSON API and every page.
Run:  python test_feature_sets.py"""
import json, re, sys
import numpy as np
import nids_common as nc, nids_common_16 as n16, nids_common_19 as n19, app as A
c = A.app.test_client(); fails = 0
def ok(n, b):
    global fails; fails += (not b); print(('PASS ' if b else 'FAIL ') + n)
NAMES = list(nc.CLASS_NAMES.values())
raw_tr, raw_te = nc.load_raw('Train'), nc.load_raw('Test')
tr, te = nc.load_three_class('Train'), nc.load_three_class('Test')
def form(r, alg='lr', fs='11'):
    d = {'algorithm': alg, 'features': fs, 'count': int(r['count']), 'dst_host_diff_srv_rate': r.dst_host_diff_srv_rate,
         'dst_host_same_src_port_rate': r.dst_host_same_src_port_rate, 'dst_host_same_srv_rate': r.dst_host_same_srv_rate,
         'dst_host_srv_count': int(r.dst_host_srv_count), 'flag': {'S0': '1', 'SF': '2'}.get(r['flag'], '0'), 'logged_in': int(r.logged_in),
         'same_srv_rate': r.same_srv_rate, 'serror_rate': r.serror_rate, 'service_http': int(r.service_http)}
    if fs in ('16', '19'): d.update({k: int(r[k]) for k in n16.EXTRA_FEATURES})
    if fs == '19': d.update({k: int(r[k]) for k in n19.EXTRA_FEATURES_19})
    return d
# 1. classes and labels
ok('exactly three classes: Normal, DOS, PROBE', NAMES == ['Normal', 'DOS', 'PROBE'] and nc.CLASS_IDS == [0, 1, 2])
ok('risk levels defined for the three classes only', set(nc.RISK_LEVELS) == {0, 1, 2})
ok('R2L/U2R attack names are not in the label map', not (nc.EXCLUDED_ATTACKS & set(nc.ATTACK_MAP)))
ok('Train: no R2L/U2R rows kept, counts = Normal 67343 / DOS 45927 / PROBE 11656', not (set(tr.attack) & nc.EXCLUDED_ATTACKS) and tr.y.value_counts().sort_index().tolist() == [67343, 45927, 11656])
ok('Test: no R2L/U2R rows kept, counts = Normal 9711 / DOS 7460 / PROBE 2421', not (set(te.attack) & nc.EXCLUDED_ATTACKS) and te.y.value_counts().sort_index().tolist() == [9711, 7460, 2421])
ok('excluded rows = all and only the R2L/U2R families', len(raw_tr) - len(tr) == int(raw_tr.attack.isin(nc.EXCLUDED_ATTACKS).sum()) and len(raw_te) - len(te) == int(raw_te.attack.isin(nc.EXCLUDED_ATTACKS).sum()))
try: nc.filter_three_class(raw_te.assign(attack='made_up_attack')); ok('unknown label raises', False)
except ValueError: ok('unknown label raises (never silently dropped)', True)
# 2. models
ok('16 / 19 feature lists = 11 + 5 / 16 + 3, no last_flag', A.FEATURE_SETS['16'] == nc.FEATURES + n16.EXTRA_FEATURES and A.FEATURE_SETS['19'] == A.FEATURE_SETS['16'] + n19.EXTRA_FEATURES_19 and all('last_flag' not in f for f in A.FEATURE_SETS.values()))
ok('all 6 models loaded (LR and RF for 11, 16, 19), no load errors', len(A.models) == 6 and not A.model_errors)
for (fs, k), m in A.models.items():
    ok(f'model {k}/{fs}: feature order == app feature list, classes == [0, 1, 2], file in expected folder', list(m.feature_names_in_) == A.FEATURE_SETS[fs] and [int(x) for x in m.classes_] == [0, 1, 2] and A.MODEL_PATHS[(fs, k)].exists())
    ok(f'model {k}/{fs}: 3 probabilities per row sum to 1', np.allclose(m.predict_proba(te[A.FEATURE_SETS[fs]].head(200)).sum(1), 1) and m.predict_proba(te[A.FEATURE_SETS[fs]].head(5)).shape[1] == 3)
    meta = {'11': nc.MODELS_DIR / 'model_metadata.json', '16': n16.MODELS_16_DIR / 'model_metadata_16.json', '19': n19.MODELS_19_DIR / 'model_metadata_19.json'}[fs]
    md = json.loads(meta.read_text()); cn = md['class_names']; ok(f'metadata {fs}: three classes, features match', len(cn) == 3 and 'R2L' not in json.dumps(md.get('class_names')) and md['features'] == A.FEATURE_SETS[fs])
# 3. app preprocessing == training preprocessing; app prediction == direct model prediction (800 random Test rows)
S = te.sample(800, random_state=3)
for fs in ('11', '16', '19'):
    feats = A.FEATURE_SETS[fs]
    Xapp = np.vstack([A.to_features(A.validate(form(r, fs=fs), fs)[0], fs).astype(float).values for _, r in S.iterrows()])
    ok(f'{fs} features: app encoding identical to training matrix (800 rows)', np.allclose(Xapp, S[feats].astype(float).values))
    for k in ('lr', 'rf'):
        direct = A.models[(fs, k)].predict(S[feats])
        via = [{v: i for i, v in nc.CLASS_NAMES.items()}[A.classify(fs, k, A.to_features(A.validate(form(r, fs=fs), fs)[0], fs))[0]] for _, r in S.iterrows()]
        ok(f'{k}/{fs}: app-path predictions == model.predict (800 rows)', (np.array(via) == direct).all())
# 4. pages and routes
for u, act in (('/', 'Dashboard'), ('/dashboard', 'Dashboard'), ('/prediction', 'Prediction'), ('/history', 'History')):
    r = c.get(u); h = r.get_data(as_text=True)
    ok(f'{u} 200, active={act}', r.status_code == 200 and re.search(r'class="active"[^>]*>' + act + '<', h) is not None)
    ok(f'{u}: no R2L/U2R text', 'R2L' not in h and 'U2R' not in h)
h = c.get('/prediction').get_data(as_text=True)
ok('prediction page: feature-set + algorithm selectors, 5 extra + 3 extra fields, 3 sample buttons (Normal/DOS/PROBE)', 'name="features"' in h and 'name="algorithm"' in h and all(f'name="{f}"' in h for f in n16.EXTRA_FEATURES + n19.EXTRA_FEATURES_19) and h.count('btn-sample"') == 3)
ok('both algorithms selectable (not disabled) on the page', 'value="lr"' in h and 'value="rf"' in h and 'value="rf"  disabled' not in h and not re.search(r'value="rf"[^>]*disabled', h))
# 5. predictions through the web form: every model, one real row per class (genuine model outputs)
n = 0
for cls in range(3):
    r = te[te.y == cls].iloc[3]
    for fs in ('11', '16', '19'):
        for k in ('lr', 'rf'):
            fm = form(r, k, fs); resp = c.post('/predict', data=fm); h = resp.get_data(as_text=True); n += 1
            shown = re.search(r'attack-result">(\w+)<', h).group(1); d = A.classify_full(fs, k, A.to_features(A.validate(fm, fs)[0], fs))
            pr = [(a, float(b)) for a, b in re.findall(r'prob-row"><span>(\w+)</span><strong>([\d.]+)%', h)]
            conf = float(re.search(r'confidence-result">([\d.]+)%', h).group(1))
            ok(f'POST {nc.CLASS_NAMES[cls]} / {k} / {fs}: shows {shown} ({conf}%), 3 probabilities, confidence = probability of shown class',
               resp.status_code == 200 and shown == d[0] and [a for a, _ in pr] == NAMES and pr == d[3] and abs(sum(b for _, b in pr) - 100) < 0.1 and abs(dict(pr)[shown] - conf) < 1e-9 and conf == max(b for _, b in pr))
h = c.get('/history').get_data(as_text=True)
ok(f'history lists the {A.HISTORY_LIMIT} most recent of {n} predictions with feature set', h.count('<tr>') - 1 == min(n, A.HISTORY_LIMIT) and '<th>Features</th>' in h)
ok('dashboard total updated', re.search(r'stat-value">%d<' % n, c.get('/').get_data(as_text=True)) is not None)
# 6. validation
r0 = te.iloc[0]; f19 = form(r0, 'lr', '19'); f16 = form(r0, 'lr', '16')
ok('16 features without extras -> 400', c.post('/predict', data={k: v for k, v in f16.items() if k not in n16.EXTRA_FEATURES}).status_code == 400)
ok('19 features without duration/src_bytes/dst_bytes -> 400', c.post('/predict', data={k: v for k, v in f19.items() if k not in n19.EXTRA_FEATURES_19}).status_code == 400)
ok('11 features without extras -> 200', c.post('/predict', data={k: v for k, v in f16.items() if k not in n16.EXTRA_FEATURES and k != 'features'}).status_code == 200)
ok('extra field out of range -> 400', c.post('/predict', data={**f16, 'hot': 99999}).status_code == 400 and c.post('/predict', data={**f19, 'src_bytes': -1}).status_code == 400)
ok('19 Test.txt maxima accepted', c.post('/predict', data={**f19, 'duration': 57715, 'src_bytes': 1379963888, 'dst_bytes': 1309937401}).status_code == 200)
ok('unknown feature set / algorithm -> 400', c.post('/predict', data={**f16, 'features': '99'}).status_code == 400 and c.post('/predict', data={**f16, 'algorithm': 'xx'}).status_code == 400)
# 7. JSON API
for fs in ('11', '16', '19'):
    for k in ('lr', 'rf'):
        fm = {kk: v for kk, v in form(r0, k, fs).items()}
        j = c.post('/results', json=fm); jj = j.get_json()
        ok(f'JSON /results {fs}/{k}: three probabilities, attack in Normal/DOS/PROBE', j.status_code == 200 and jj['features'] == int(fs) and sorted(jj['probabilities']) == sorted(NAMES) and jj['attack'] in NAMES and abs(sum(jj['probabilities'].values()) - 100) < 0.1)
ok('GET /predict redirects', c.get('/predict').status_code == 302); ok('unknown page 404', c.get('/nope').status_code == 404)
# 8. the shipped sample buttons are real Test.txt rows and give genuine (not forced) predictions
samples = [json.loads(x) for x in re.findall(r"data-sample='(\{.*?\})'", c.get('/prediction').get_data(as_text=True))]
for s_, cls in zip(samples, (0, 1, 2)):
    m_ = te
    for k_, v_ in s_.items(): m_ = m_[m_['flag'].map(lambda x: {'S0': '1', 'SF': '2'}.get(x, '0')) == v_] if k_ == 'flag' else m_[m_[k_].astype(float) == float(v_)]
    ok(f'sample button for {nc.CLASS_NAMES[cls]} matches real Test.txt row(s) of that class', len(m_) > 0 and (m_.y == cls).any())
print('\nFAILURES:', fails); sys.exit(1 if fails else 0)
