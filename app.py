import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template, session, redirect, url_for

import nids_common as nc
import nids_common_16 as nc16
import nids_common_19 as nc19

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'network-security-project-key')

HISTORY_LIMIT = 15
HIGH_RISK = ('High Risk',)

# Models are trained by train_compare.py (11 features), train_compare_16.py and train_compare_19.py on the
# same data and the same three-class mapping (Normal, DOS, PROBE). Each feature set has its own fixed feature order.
FEATURE_SETS = {'11': nc.FEATURES, '16': nc16.FEATURES_16, '19': nc19.FEATURES_19}
FEATURE_SET_NAMES = {'11': '11 features (original)', '16': '16 features (adds 5 content features)',
                     '19': '19 features (adds duration, src_bytes, dst_bytes)'}
DEFAULT_FEATURE_SET = '11'
MODEL_FILES = {'lr': 'model_lr.pkl', 'rf': 'model_rf.pkl'}
MODEL_PATHS = {('11', k): nc.MODELS_DIR / f for k, f in MODEL_FILES.items()}
MODEL_PATHS.update({('16', k): nc16.MODELS_16_DIR / f for k, f in nc16.MODEL_FILES_16.items()})
MODEL_PATHS.update({('19', k): nc19.MODELS_19_DIR / f for k, f in nc19.MODEL_FILES_19.items()})
MODEL_NAMES = {'lr': 'Logistic Regression', 'rf': 'Random Forest'}
DEFAULT_ALGORITHM = 'lr'

# Input spec for the 10 form fields common to both feature sets. The model's 11 features are
# derived from them: 'flag' becomes flag_S0 + flag_SF. kind: int / rate (0-1) / choice.
FIELDS = {
    'count':                       dict(kind='int', min=0, max=511),
    'dst_host_diff_srv_rate':      dict(kind='rate'),
    'dst_host_same_src_port_rate': dict(kind='rate'),
    'dst_host_same_srv_rate':      dict(kind='rate'),
    'dst_host_srv_count':          dict(kind='int', min=0, max=255),
    'flag':                        dict(kind='choice', choices={'0': 'Other', '1': 'S0', '2': 'SF'}),
    'logged_in':                   dict(kind='choice', choices={'0': 'No', '1': 'Yes'}),
    'same_srv_rate':               dict(kind='rate'),
    'serror_rate':                 dict(kind='rate'),
    'service_http':                dict(kind='choice', choices={'0': 'No', '1': 'Yes'}),
}
# Five extra fields, required only when the 16-feature set is selected.
EXTRA_FIELDS = {k: (dict(kind='choice', choices=v['choices']) if 'choices' in v else dict(kind='int', min=v['min'], max=v['max']))
                for k, v in nc16.EXTRA_SPECS.items()}


EXTRA_FIELDS_19 = {k: dict(kind='int', min=v['min'], max=v['max']) for k, v in nc19.EXTRA_SPECS_19.items()}


def fields_for(fs):
    if fs == '19':
        return {**FIELDS, **EXTRA_FIELDS, **EXTRA_FIELDS_19}
    return {**FIELDS, **EXTRA_FIELDS} if fs == '16' else FIELDS


# ---- load every model once; a missing/unreadable model is reported, not fatal ----
models, model_errors = {}, {}
for (_fs, _key), _path in MODEL_PATHS.items():
    _label = f'{MODEL_NAMES[_key]} ({_fs} features)'
    try:
        _m = joblib.load(_path)
        # Safety checks: identical feature order and exactly the three classes 0-2 for every model.
        if list(_m.feature_names_in_) != FEATURE_SETS[_fs]:
            raise ValueError('feature order does not match the expected feature list')
        if [int(c) for c in _m.classes_] != nc.CLASS_IDS:
            raise ValueError('model classes are not the three classes 0-2 (Normal, DOS, PROBE)')
        models[(_fs, _key)] = _m
    except FileNotFoundError:
        model_errors[(_fs, _key)] = f'{_label} model file {_path.name} not found. Run: python train_compare{"" if _fs == "11" else "_" + _fs}.py'
    except Exception as exc:  # e.g. scikit-learn version mismatch
        model_errors[(_fs, _key)] = f'Could not load {_label} ({_path.name}): {exc}.'


def validate(data, fs=DEFAULT_FEATURE_SET):
    """Validate raw form/JSON values. Returns (clean_values, errors)."""
    clean, errors = {}, {}
    for name, spec in fields_for(fs).items():
        raw = str(data.get(name, '')).strip()
        if raw == '':
            errors[name] = 'Required.'
            continue
        if spec['kind'] == 'choice':
            if raw not in spec['choices']:
                errors[name] = 'Choose one of: ' + ', '.join(spec['choices'])
            else:
                clean[name] = raw
            continue
        try:
            num = float(raw)
        except ValueError:
            errors[name] = 'Enter a number.'
            continue
        lo, hi = (spec['min'], spec['max']) if spec['kind'] == 'int' else (0.0, 1.0)
        if not np.isfinite(num) or not lo <= num <= hi:
            errors[name] = f'Must be between {lo} and {hi}.'
        elif spec['kind'] == 'int' and num != int(num):
            errors[name] = 'Must be a whole number.'
        else:
            clean[name] = int(num) if spec['kind'] == 'int' else num
    return clean, errors


def choose_algorithm(data):
    """Return (feature_set, key, error). The feature set and algorithm must be known, loaded models."""
    fs = str(data.get('features', DEFAULT_FEATURE_SET)).strip() or DEFAULT_FEATURE_SET
    key = str(data.get('algorithm', DEFAULT_ALGORITHM)).strip() or DEFAULT_ALGORITHM
    if fs not in FEATURE_SETS:
        return None, None, 'Choose the 11-, 16- or 19-feature set.'
    if key not in MODEL_FILES:
        return None, None, 'Choose Logistic Regression or Random Forest.'
    if (fs, key) not in models:
        return None, None, model_errors.get((fs, key), f'{MODEL_NAMES[key]} ({fs} features) is not available.')
    return fs, key, None


def to_features(v, fs=DEFAULT_FEATURE_SET):
    """Validated inputs -> one-row DataFrame in the exact training feature order.
    The same frame is given to either algorithm of that feature set. No scaling here: the Logistic
    Regression pipeline scales internally, and Random Forest needs no scaling."""
    flag_s0, flag_sf = nc.encode_flag({'1': 'S0', '2': 'SF'}.get(v['flag'], 'OTHER'))
    row = {
        'count': v['count'],
        'dst_host_diff_srv_rate': v['dst_host_diff_srv_rate'],
        'dst_host_same_src_port_rate': v['dst_host_same_src_port_rate'],
        'dst_host_same_srv_rate': v['dst_host_same_srv_rate'],
        'dst_host_srv_count': v['dst_host_srv_count'],
        'flag_S0': flag_s0,
        'flag_SF': flag_sf,
        'logged_in': int(v['logged_in']),
        'same_srv_rate': v['same_srv_rate'],
        'serror_rate': v['serror_rate'],
        'service_http': int(v['service_http']),
    }
    if fs in ('16', '19'):
        for name in nc16.EXTRA_FEATURES:
            row[name] = int(v[name])
    if fs == '19':
        for name in nc19.EXTRA_FEATURES_19:
            row[name] = int(v[name])
    return pd.DataFrame([row], columns=FEATURE_SETS[fs])


def classify_full(fs, key, X):
    """Predict with one model. Returns the class name, risk level, confidence (the model's own probability of the
    predicted class, in %) and the probabilities of all three classes. The class is the one with the highest
    probability; nothing is adjusted or forced."""
    model = models[(fs, key)]
    proba = model.predict_proba(X)[0]
    best = int(np.argmax(proba))
    class_id = int(model.classes_[best])
    probs = [(nc.CLASS_NAMES[int(c)], round(float(p) * 100, 2)) for c, p in zip(model.classes_, proba)]
    return nc.CLASS_NAMES[class_id], nc.RISK_LEVELS[class_id], round(float(proba[best]) * 100, 2), probs


def classify(fs, key, X):
    return classify_full(fs, key, X)[:3]


def get_stats():
    """Running totals for this browser session (kept separately so they are not
    limited to the 15 rows shown in the history table)."""
    stats = session.get('stats')
    if stats is None:  # session created before the dashboard existed: rebuild from history
        hist = session.get('history', [])
        stats = {'total': len(hist),
                 'normal': sum(h['attack'] == 'Normal' for h in hist),
                 'high': sum(h['risk'] in HIGH_RISK for h in hist)}
    return stats


def summary():
    stats = get_stats()
    return {'total': stats['total'], 'normal': stats['normal'],
            'attacks': stats['total'] - stats['normal'], 'high': stats['high']}


def page(template, active, **ctx):
    """Render one of the three sections (dashboard / prediction / history) inside the shared layout."""
    ctx['active'] = active
    ctx.setdefault('history_limit', HISTORY_LIMIT)
    ctx.setdefault('history', session.get('history', []))
    ctx.setdefault('summary', summary())
    ctx.setdefault('model_info', {'features': len(nc.FEATURES), 'classes': len(nc.CLASS_NAMES)})
    ctx.setdefault('algorithms', [(k, MODEL_NAMES[k], any((fs, k) in models for fs in FEATURE_SETS)) for k in MODEL_FILES])
    # Availability of every model, for the dashboard: [(feature-set label, [(algorithm, loaded?)])]
    ctx.setdefault('availability', [(FEATURE_SET_NAMES[fs], [(MODEL_NAMES[k], (fs, k) in models) for k in MODEL_FILES if (fs, k) in MODEL_PATHS]) for fs in FEATURE_SETS])
    ctx.setdefault('extra_features_19', nc19.EXTRA_FEATURES_19)
    ctx.setdefault('feature_sets', FEATURE_SET_NAMES)
    ctx.setdefault('extra_features', nc16.EXTRA_FEATURES)
    ctx.setdefault('selected_feature_set', DEFAULT_FEATURE_SET)
    ctx.setdefault('selected_algorithm', DEFAULT_ALGORITHM)
    ctx.setdefault('errors', {})
    ctx.setdefault('values', {})
    ctx.setdefault('model_error', ' | '.join(model_errors.values()) or None)
    return render_template(template, **ctx)


@app.route('/')
@app.route('/dashboard')
def dashboard():
    return page('dashboard.html', 'dashboard')


@app.route('/prediction')
def prediction():
    return page('prediction.html', 'prediction')


@app.route('/history')
def history():
    return page('history.html', 'history')


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':  # the form posts here; a direct visit goes to the Prediction page
        return redirect(url_for('prediction'))
    selected = request.form.get('algorithm', DEFAULT_ALGORITHM)
    selected_fs = request.form.get('features', DEFAULT_FEATURE_SET)
    if selected_fs not in FEATURE_SETS:
        selected_fs = DEFAULT_FEATURE_SET
    fs, key, algo_error = choose_algorithm(request.form)
    values, errors = validate(request.form, fs or selected_fs)
    if algo_error:
        errors['_'] = algo_error
    if errors:
        return page('prediction.html', 'prediction', errors=errors, values=request.form, selected_algorithm=selected,
                    selected_feature_set=selected_fs), (503 if not models else 400)

    try:
        output, risk_level, confidence, probabilities = classify_full(fs, key, to_features(values, fs))
    except Exception:  # never crash the page on an unexpected model error
        app.logger.exception('Prediction failed')
        return page('prediction.html', 'prediction', errors={'_': 'Prediction failed unexpectedly. Please check the inputs and try again.'},
                    values=request.form, selected_algorithm=selected, selected_feature_set=selected_fs), 500

    # Update the running totals first (get_stats may rebuild from the old history),
    # then add this prediction to the history table.
    stats = dict(get_stats())
    stats['total'] += 1
    stats['normal'] += output == 'Normal'
    stats['high'] += risk_level in HIGH_RISK
    session['stats'] = stats

    history = session.get('history', [])
    history.append({'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'algorithm': MODEL_NAMES[key], 'features': fs,
                    'attack': output, 'risk': risk_level, 'confidence': confidence})
    session['history'] = history[-HISTORY_LIMIT:]

    return page('prediction.html', 'prediction', output=output, risk_level=risk_level, confidence=confidence, algorithm_name=MODEL_NAMES[key], feature_set_name=FEATURE_SET_NAMES[fs],
                risk_css=risk_level.split()[0].lower(), is_attack=output != 'Normal', probabilities=probabilities,
                values=request.form, history=session['history'], selected_algorithm=key, selected_feature_set=fs)


@app.route('/results', methods=['POST'])
def results():
    """JSON API: send the 10 form fields (see FIELDS) plus optional "algorithm": "lr" or "rf" and
    "features": "11" (default), "16" (then also the five EXTRA_FIELDS) or "19" (also duration, src_bytes, dst_bytes)."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error='Send a JSON object.'), 400
    fs, key, algo_error = choose_algorithm(data)
    if algo_error:
        return jsonify(error=algo_error), (503 if not models else 400)
    values, errors = validate(data, fs)
    if errors:
        return jsonify(errors=errors), 400
    try:
        output, risk_level, confidence, probabilities = classify_full(fs, key, to_features(values, fs))
    except Exception:
        app.logger.exception('Prediction failed')
        return jsonify(error='Prediction failed unexpectedly.'), 500
    return jsonify(algorithm=MODEL_NAMES[key], features=int(fs), attack=output, risk=risk_level, confidence=confidence,
                   probabilities=dict(probabilities))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
