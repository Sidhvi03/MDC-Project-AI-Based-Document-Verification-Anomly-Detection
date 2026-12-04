import csv
import hashlib
import io
import json
import logging
import os
from app.modules.auth import init_auth
from pathlib import Path

from flask import Flask, Response, abort, flash, redirect, render_template, request, send_file, url_for
from werkzeug.utils import secure_filename

from app.config import BASE_DIR, CONVERTED_DIR, MAX_CONTENT_LENGTH, UPLOAD_DIR
from app.database.database import get_all, get_audit_logs, get_by_hash, init_db, insert, log_event
from app.ml.inference import MlEngine
from app.modules.anomaly_detection import score_anomaly
from app.modules.decision_engine import decide
from app.modules.duplicate_detection import detect_duplicate
from app.modules.extraction import extract_fields
from app.modules.fingerprint import build_fingerprint
from app.modules.ingestion import to_working_image, validate_upload
from app.modules.ocr import LOW_CONF, extract_party_names_by_layout, field_evidence, run_ocr
from app.modules.ocr_fallback import recover_invoice_number
from app.modules.preprocessing import preprocess_image
from app.modules.validation import validate_fields

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

init_auth(app)

init_db()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_DIR = BASE_DIR / 'model_artifacts'
_ENGINE = None
_ENGINE_TRIED = False
DECISION_LABEL = {'DUPLICATE': 'duplicate', 'MODIFIED': 'modified', 'NO_MATCH': 'unique',
                  'NOT_CHECKABLE': 'not_checkable', 'POSSIBLE_DUPLICATE': 'possible duplicate'}
DECISION_LETTER = {'DUPLICATE': 'D', 'MODIFIED': 'M', 'NO_MATCH': 'U'}


def get_engine():
    """The trained model of Steps 8-9 (model_artifacts/selected_model.joblib), loaded once.
    None means: use the rule-based duplicate detection of Step 5 (also when DUPLICATE_ENGINE=rules)."""
    global _ENGINE, _ENGINE_TRIED
    if os.getenv('DUPLICATE_ENGINE', 'auto').lower() == 'rules':
        return None
    if not _ENGINE_TRIED:
        _ENGINE_TRIED = True
        try:
            _ENGINE = MlEngine.load(MODEL_DIR)
        except Exception:
            logger.exception('Could not load the trained model; using the rule-based detection')
            _ENGINE = None
    return _ENGINE


def find_duplicates(fields, fingerprint, history):
    engine = get_engine()
    if engine is not None:
        try:
            return engine.analyse(fields, fingerprint, history)
        except Exception:
            logger.exception('Model inference failed; falling back to the rule-based detection')
    result = detect_duplicate(fields, history, fingerprint)
    result.setdefault('engine', 'rules')
    return result


def find_record(record_id):
    return next((r for r in get_all() if r['id'] == record_id), None)


def display_decision(record):
    detail = json.loads(record.get('duplicate_detail') or '{}') or {}
    label = DECISION_LABEL.get(record.get('duplicate_status'), '').replace(' ', '_')
    if label == 'unique' and detail.get('compared') == 0:
        return 'first_invoice' if detail.get('skipped') == 0 else 'not_checkable'
    return label


@app.get('/')
def dashboard():
    records = get_all()
    statuses = [r['status'] for r in records]
    counts = {'total': len(records), 'valid': statuses.count('VALID'),
              'review': statuses.count('NEEDS REVIEW'),
              'flagged': statuses.count('SUSPICIOUS') + statuses.count('POSSIBLE DUPLICATE')}
    counts['other'] = counts['total'] - counts['valid'] - counts['review'] - counts['flagged']
    q = request.args.get('q', '').strip()
    status = request.args.get('status', '')
    decision = request.args.get('decision', '')
    for r in records:
        r['reasons_list'] = json.loads(r['reasons'])
        r['decision_label'] = display_decision(r)
    records = [r for r in records if
               (not q or any(q.casefold() in str(r.get(k) or '').casefold()
                             for k in ('file_name', 'invoice_no', 'seller')))
               and (not status or r['status'] == status)
               and (not decision or r['decision_label'] == decision)]
    return render_template('dashboard.html', records=records, counts=counts,
                           q=q, status=status, decision=decision)


@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'GET':
        return render_template('upload.html')
    f = request.files.get('invoice')
    if not f or not f.filename:
        flash('Choose an invoice file first.')
        return redirect(url_for('upload'))
    name = secure_filename(f.filename)
    if not name:
        flash('The filename is invalid.')
        return redirect(url_for('upload'))
    content = f.read()

    # STEP 1 - Ingestion: validate the real file content before anything is saved
    check = validate_upload(name, content)
    if not check['ok']:
        log_event('rejected', name, status='REJECTED', details={'reason': check['error']})
        flash(check['error'])
        return redirect(url_for('upload'))
    digest = hashlib.sha256(content).hexdigest()
    old = get_by_hash(digest)
    if old:                                         # exactly the same file (same bytes) was verified before
        log_event('exact_file_duplicate', name, old['id'], decision='D', score=1.0, status=old['status'],
                  details={'matched_record': old['id']})
        flash(f"This exact file was already verified earlier (record #{old['id']}), so that result is shown.")
        return redirect(url_for('result', record_id=old['id']))
    path = UPLOAD_DIR / name
    if path.exists():
        path = UPLOAD_DIR / f'{path.stem}_{digest[:8]}{path.suffix}'
    path.write_bytes(content)                       # the original is stored untouched
    try:
        work = to_working_image(path, check['kind'])            # PDF/TIFF/BMP -> PNG, JPG/PNG unchanged
        # STEP 2 - quality check + adaptive preprocessing (clean images pass through unchanged)
        prep, quality = preprocess_image(work)
        # STEP 3 - ONE OCR pass: text + word confidence + word boxes
                # STEP 3 - Primary OCR: text, confidence and word boxes
        ocr = run_ocr(prep)

        fields = extract_fields(ocr['text'])

        fields.update(
            extract_party_names_by_layout(prep, ocr=ocr)
        )

        evidence = field_evidence(
            fields, ocr['words']
        )

        # STEP 3B - Selective OCR fallback
        # Recover missing invoice number without replacing
        # successfully extracted primary fields.
        primary_invoice_no = fields.get('invoice_no')

        fields, evidence = recover_invoice_number(
            prep,
            fields,
            evidence,
        )

        fallback_recovered = bool(
            not primary_invoice_no
            and fields.get('invoice_no')
        )

        ocr_report = {
            'image': Path(prep).name,
            'mean_conf': ocr['mean_conf'],
            'words': len(ocr['words']),
            'fields': evidence,
            'primary_psm': 6,
            'fallback_psm': 3 if not primary_invoice_no else None,
            'fallback_recovered': fallback_recovered,
        }
        # STEP 4 - fingerprint / feature vector (I, V, D, A, T and the page hash P)
        fingerprint = build_fingerprint(fields, prep)
        validation = validate_fields(fields)
        for key, label in (('invoice_no', 'Invoice number'), ('invoice_date', 'Invoice date'), ('total', 'Total')):
            e = evidence.get(key)
            if e and e['conf'] < LOW_CONF:
                validation['issues'].append(f"{label} was read with low OCR confidence ({e['conf']}%).")
        if 'blurry' in quality['problems']:
            validation['issues'].append('Image looks blurry; extracted values may be unreliable.')
        if check['pages'] > 1:
            validation['issues'].append(f"PDF has {check['pages']} pages; only page 1 was analysed.")
        history = get_all()
        # STEP 5 / 10 - compare with every earlier invoice: trained model (or the rules when no model is available)
        duplicate = find_duplicates(fields, fingerprint, history)
        anomaly = score_anomaly(fields)
        decision = decide(validation, duplicate, anomaly)
        rid = insert(fields, decision, duplicate, anomaly, digest, path.name, quality, ocr_report, fingerprint)
        log_event('processed', path.name, rid, decision=(None if duplicate.get('compared') == 0 else DECISION_LETTER.get(duplicate.get('status'))),
                  score=duplicate.get('confidence', duplicate.get('score')), status=decision['status'],
                  details={'engine': duplicate.get('engine'), 'match_id': duplicate.get('match_id'),
                           'duplicate_status': duplicate.get('status'),
                            'compared': duplicate.get('compared'), 'skipped': duplicate.get('skipped')})
        return redirect(url_for('result', record_id=rid))
    except Exception as exc:
        logger.exception('Invoice processing failed')
        log_event('failed', path.name, status='FAILED', details={'error': str(exc)[:300]})
        message = ('OCR engine is unavailable. Check that Tesseract is installed and configured.' if 'tesseract' in str(exc).lower()
                   else 'Could not process this image. Check that it is a valid, readable invoice image.')
        flash(message)
        return redirect(url_for('upload'))


@app.get('/result/<int:record_id>')
def result(record_id):
    record = find_record(record_id)
    if not record:
        abort(404)
    parse = lambda key: json.loads(record[key]) if record.get(key) else None
    return render_template('result.html', record=record, reasons=json.loads(record['reasons']), quality=parse('quality'),
                           ocr=parse('ocr_conf'), fingerprint=parse('fingerprint'), dup=parse('duplicate_detail'))


@app.get('/result/<int:record_id>/report')
def report(record_id):
    """A clean page for printing / saving as PDF from the browser."""
    record = find_record(record_id)
    if not record:
        abort(404)
    parse = lambda key: json.loads(record[key]) if record.get(key) else None
    return render_template('report.html', record=record, reasons=json.loads(record['reasons']), ocr=parse('ocr_conf'), dup=parse('duplicate_detail'))


@app.get('/image/<int:record_id>')
def image(record_id):
    """The invoice picture of a record (for PDF/TIFF/BMP uploads: the PNG that was made from it)."""
    record = find_record(record_id)
    if not record:
        abort(404)
    path = UPLOAD_DIR / record['file_name']
    if path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
        path = CONVERTED_DIR / f"{Path(record['file_name']).stem}.png"
    if not path.exists():
        abort(404)
    return send_file(path)


def filtered_audit():
    q = request.args.get('q', '').strip()
    action = request.args.get('action', '')
    status = request.args.get('status', '')
    logs = get_audit_logs(5000)
    actions = sorted({e['action'] for e in logs})
    statuses = sorted({e['status'] for e in logs if e['status']})
    for e in logs:
        details = json.loads(e.get('details') or '{}') or {}
        e['details_text'] = ', '.join(f'{k}: {v}' for k, v in details.items() if v is not None)
        e['decision_text'] = {'U': 'Unique (U)', 'D': 'Duplicate (D)', 'M': 'Modified (M)'}.get(e['decision'], '—')
        if details.get('duplicate_status') == 'NOT_CHECKABLE':
            e['decision_text'] = 'Inconclusive'
        elif details.get('duplicate_status') == 'NO_MATCH' and details.get('compared') == 0:
            e['decision_text'] = 'First invoice' if details.get('skipped') == 0 else 'Inconclusive'
    filtered = [e for e in logs if (not action or e['action'] == action)
                and (not status or e['status'] == status)
                and (not q or any(q.casefold() in str(e.get(k) or '').casefold()
                                  for k in ('file_name', 'record_id', 'details_text', 'decision_text')))]
    return filtered, actions, statuses, q, action, status, len(logs)


@app.get('/audit')
def audit():
    logs, actions, statuses, q, action, status, total = filtered_audit()
    return render_template('audit.html', logs=logs, actions=actions, statuses=statuses,
                           q=q, action=action, status=status, total=total)


def csv_safe(value):
    if isinstance(value, str) and (value.lstrip().startswith(('=', '+', '-', '@'))
                                   or value.startswith(('\t', '\r', '\n'))):
        return "'" + value
    return value


@app.get('/audit.csv')
def audit_csv():
    logs, *_ = filtered_audit()
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(['id', 'time', 'action', 'file', 'record_id', 'decision', 'score', 'status', 'details'])
    for e in logs:
        writer.writerow([csv_safe(e[k]) for k in ('id', 'created_at', 'action', 'file_name', 'record_id', 'decision', 'score', 'status', 'details')])
    return Response(buffer.getvalue(), mimetype='text/csv', headers={'Content-Disposition': 'attachment; filename=audit_log.csv'})


if __name__ == '__main__':
    app.run(debug=False)