
from pathlib import Path
import os
import shutil

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[1]

# Load persistent local configuration.
# Deployment environment variables take priority.
load_dotenv(BASE_DIR / ".env", override=False)


UPLOAD_DIR = BASE_DIR / 'data' / 'uploads'
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = BASE_DIR / 'results' / 'verification.db'
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {
    '.pdf', '.jpg', '.jpeg', '.png',
    '.tif', '.tiff', '.bmp'
}

MAX_CONTENT_LENGTH = 15 * 1024 * 1024


def find_tesseract(env_value='', which=shutil.which, candidates=None):
    """Find the installed Tesseract executable."""

    if env_value:
        return env_value

    if which('tesseract'):
        return ''

    if candidates is None:
        candidates = [
            Path(os.environ.get(
                'ProgramFiles', r'C:\Program Files'
            )) / 'Tesseract-OCR' / 'tesseract.exe',

            Path(os.environ.get(
                'ProgramFiles(x86)', r'C:\Program Files (x86)'
            )) / 'Tesseract-OCR' / 'tesseract.exe',

            Path(os.environ.get(
                'LOCALAPPDATA', ''
            )) / 'Programs' / 'Tesseract-OCR' / 'tesseract.exe',
        ]

    for candidate in candidates:
        if Path(candidate).is_file():
            return str(candidate)

    return ''


TESSERACT_CMD = find_tesseract(
    os.getenv('TESSERACT_CMD', '').strip()
)

CONVERTED_DIR = BASE_DIR / 'data' / 'converted'
CONVERTED_DIR.mkdir(parents=True, exist_ok=True)

PDF_RENDER_DPI = int(os.getenv('PDF_RENDER_DPI', '300'))

MAX_PDF_PAGES = 20
MIN_IMAGE_SIDE = 200

PREPROCESSED_DIR = BASE_DIR / 'data' / 'preprocessed'
PREPROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ML reference dataset (Steps 6-10)

REFERENCE_IMAGES_DIR = (
    BASE_DIR / 'data' / 'reference' / 'images'
)

REFERENCE_ANNOTATIONS_DIR = (
    BASE_DIR / 'data' / 'reference' / 'annotations'
)

PROCESSED_DIR = BASE_DIR / 'data' / 'processed'

SYNTHETIC_DIR = BASE_DIR / 'data' / 'synthetic'

REFERENCE_DB_PATH = (
    BASE_DIR / 'data' / 'reference_dataset.db'
)
