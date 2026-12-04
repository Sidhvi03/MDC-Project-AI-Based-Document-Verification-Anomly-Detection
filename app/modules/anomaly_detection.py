
import csv
import json
import math
import logging

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from app.config import BASE_DIR
from app.modules.extraction import normalize_amount


ANNOTATION_DIR = BASE_DIR / 'data' / 'reference' / 'annotations'

ANOMALY_MODEL_PATH = (
    BASE_DIR / 'model_artifacts' / 'anomaly_model.joblib'
)

MIN_REFERENCE = 30
CONTAMINATION = 0.02
BAND_MARGIN = 0.001

_cache = {}
logger = logging.getLogger(__name__)


def _to_amount(raw):
    """Annotation amount -> float, skipping tax-rate labels."""
    if raw is None or '%' in str(raw):
        return None

    value = normalize_amount(raw)

    return (
        float(value)
        if value is not None and math.isfinite(value)
        else None
    )


def load_reference_pairs():
    """Load total and tax for labeled Batch 1 invoices."""
    pairs, seen = [], set()

    if not ANNOTATION_DIR.exists():
        return pairs

    for path in sorted(ANNOTATION_DIR.glob('*.csv')):
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                name = str(row.get('File Name', '')).strip()

                if name in seen:
                    continue

                seen.add(name)

                try:
                    sub = json.loads(
                        row.get('Json Data', '{}')
                    ).get('subtotal', {})
                except (ValueError, AttributeError):
                    continue

                total = _to_amount(sub.get('total'))
                tax = _to_amount(sub.get('tax'))

                if total and tax and total > 0 and tax > 0:
                    pairs.append((total, tax))

    return pairs


def _features(total, tax):
    return [
        math.log1p(total),
        math.log1p(tax),
        tax / total
    ]


def _load_saved_model():
    """Load the trusted, pre-trained deployment artifact."""
    if not ANOMALY_MODEL_PATH.is_file():
        return None

    try:
        artifact = joblib.load(ANOMALY_MODEL_PATH)

        forest, lo, hi = artifact['model']
        count = int(artifact['reference_count'])

        if not isinstance(forest, IsolationForest):
            raise ValueError('Invalid anomaly model type.')

        if getattr(forest, 'n_features_in_', None) != 3:
            raise ValueError('Invalid anomaly feature count.')

        if count < MIN_REFERENCE:
            raise ValueError('Insufficient reference count.')

        lo, hi = float(lo), float(hi)

        if not (
            math.isfinite(lo)
            and math.isfinite(hi)
            and lo <= hi
        ):
            raise ValueError('Invalid tax-ratio thresholds.')

        _cache['count'] = count
        _cache['source'] = 'saved_artifact'

        logger.info(
            'Saved anomaly model loaded: %s reference invoices.',
            count
        )

        return forest, lo, hi

    except Exception:
        logger.exception('Unable to load saved anomaly model.')
        return None


def _get_model():
    """Reuse a saved model or fit from local reference data."""
    if 'model' in _cache:
        return _cache['model']

    saved = _load_saved_model()

    if saved is not None:
        _cache['model'] = saved
        return saved

    # Local research fallback.
    pairs = load_reference_pairs()
    _cache['count'] = len(pairs)

    if len(pairs) < MIN_REFERENCE:
        _cache['model'] = None
        _cache['source'] = 'unavailable'
        return None

    X = np.array([
        _features(t, x) for t, x in pairs
    ])

    ratios = X[:, 2]

    forest = IsolationForest(
        n_estimators=300,
        contamination=CONTAMINATION,
        random_state=42
    ).fit(X)

    _cache['model'] = (
        forest,
        float(ratios.min() - BAND_MARGIN),
        float(ratios.max() + BAND_MARGIN)
    )

    _cache['source'] = 'local_reference'

    return _cache['model']


def score_anomaly(fields):
    """Tax-share rule and Isolation Forest.

    Review signal only, not proof of fraud.
    """
    total = fields.get('total')
    tax = fields.get('tax_amount')

    if total is None or total <= 0:
        return {
            'status': 'NOT_SCORED',
            'reason': (
                'A positive numeric total is required '
                'for anomaly scoring.'
            )
        }

    if tax is None or tax <= 0:
        return {
            'status': 'NOT_SCORED',
            'reason': (
                'Tax amount was not extracted, so the '
                'tax-based anomaly check was skipped.'
            )
        }

    loaded = _get_model()

    if loaded is None:
        return {
            'status': 'NOT_SCORED',
            'reason': (
                f"Only {_cache.get('count', 0)} usable "
                f"reference invoices; at least "
                f"{MIN_REFERENCE} are required."
            )
        }

    forest, lo, hi = loaded

    ratio = tax / total
    reasons = []

    if ratio < lo or ratio > hi:
        reasons.append(
            f'Tax is {ratio:.1%} of the total; '
            f'reference invoices stay between '
            f'{lo:.1%} and {hi:.1%}.'
        )

    sample = np.array([
        _features(float(total), float(tax))
    ])

    score = float(
        forest.decision_function(sample)[0]
    )

    if int(forest.predict(sample)[0]) == -1:
        reasons.append(
            'Isolation Forest found the total/tax '
            'combination unusual compared with '
            'the reference invoices.'
        )

    return {
        'status': (
            'REVIEW_ANOMALY'
            if reasons
            else 'NO_ANOMALY_FLAG'
        ),
        'reason': (
            ' '.join(reasons)
            if reasons
            else 'Total and tax look consistent '
                 'with the reference invoices.'
        ),
        'decision_score': round(score, 6),
        'reference_count': _cache.get('count', 0)
    }
