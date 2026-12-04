# AI-Based Document Verification and Duplicate Invoice Detection System

## Overview

An AI-assisted invoice verification system designed to identify duplicate invoices, detect potentially modified documents, extract structured invoice information, and flag suspicious financial inconsistencies for manual review.

The system combines Optical Character Recognition (OCR), image preprocessing, document fingerprinting, machine learning, rule-based validation, and anomaly detection within a Flask-based web application.

## Live Deployment

**Live Application:** https://ai-document-verification-vve6.onrender.com

The application is deployed on Render using Docker and Gunicorn, with automatic deployment through GitHub.

### Access Information

- The application uses password-protected, single-admin authentication.
- Authorized users require administrator-provided login credentials.
- Public self-registration is not currently supported.
- The free hosting instance may take 50 seconds or more to respond after inactivity.
- Uploaded documents and SQLite verification history may be lost after an instance restart or redeployment.

### Final Testing Status

- Automated regression tests: **201/201 passed**
- Live functionality checks: **15/15 completed**
- Duplicate detection, modified invoice detection, anomaly scoring, OCR fallback, authentication, audit logging, CSV export and printable reports have been functionally verified.

### Research Disclaimer

This application is an academic research prototype. Verification flags are indicators requiring human review and are not definitive proof of fraud or document authenticity. Performance on synthetic evaluation data does not guarantee equivalent performance on real-world invoices.

## Key Features

- Secure administrator authentication
- Invoice image and PDF upload
- Automated image preprocessing
- Tesseract OCR with selective fallback
- Structured invoice field extraction
- SHA-256 exact-file duplicate detection
- Perceptual image hashing
- Machine learning-based duplicate and modified invoice detection
- Financial validation and anomaly detection
- Explainable verification decisions
- Inconclusive comparison handling
- Searchable verification dashboard
- Audit logging and filtered CSV export
- Printable verification reports

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Web framework | Flask |
| Frontend | HTML, CSS, Jinja2 |
| Database | SQLite |
| OCR | Tesseract |
| Image processing | OpenCV, Pillow |
| PDF processing | PyMuPDF |
| Machine learning | Scikit-learn |
| Classification | Random Forest |
| Anomaly detection | Isolation Forest and validation rules |
| Data processing | NumPy, Pandas |
| Deployment | Docker, Gunicorn, Render |

## System Workflow

1. Authenticate the administrator.
2. Upload an invoice document.
3. Validate the uploaded file and calculate its SHA-256 hash.
4. Check for exact-file duplicates.
5. Preprocess the document image.
6. Extract invoice information using OCR.
7. Generate structured document fingerprints.
8. Compare the invoice with eligible historical records.
9. Perform financial validation and anomaly detection.
10. Generate an explainable verification decision.
11. Store the verification result and audit information.

## Machine Learning Approach

The selected Random Forest classifier uses six similarity features:

| Feature | Description |
|---|---|
| I | Invoice number similarity |
| V | Vendor similarity |
| D | Invoice date similarity |
| A | Invoice amount similarity |
| P | Perceptual image hash similarity |
| T | Tax amount similarity |

The classifier distinguishes between unique, duplicate, and modified invoice pairs.

When sufficient comparable evidence is unavailable, the application can return an inconclusive duplicate check rather than presenting an unsupported classification.

## Experimental Results

| Evaluation metric | Result |
|---|---:|
| Reference invoices | 1,413 |
| Generated invoice pairs | 6,000 |
| Training pairs | 4,800 |
| Held-out testing pairs | 1,200 |
| Selected classifier | Six-feature Random Forest |
| Cross-validation macro F1 | 99.85% |
| Synthetic test accuracy | 99.92% |
| Correct held-out predictions | 1,199 / 1,200 |
| Automated software tests passed | 197 / 197 |

These classification results were obtained using controlled synthetic invoice pairs with source-aware dataset splitting. They do not establish independent real-world fraud detection accuracy.

## Verification Outcomes

- **VALID:** No configured verification issue was identified.
- **NEEDS REVIEW:** Missing information, validation issues, or inconclusive evidence requires manual examination.
- **SUSPICIOUS:** Duplicate or potentially modified invoice evidence was identified.

A verification outcome is an automated decision-support signal, not definitive proof of authenticity or fraud.

## Project Structure

```text
AI_Document_Verification/
├── app/
│   ├── database/
│   ├── ml/
│   ├── modules/
│   ├── static/
│   ├── templates/
│   ├── config.py
│   └── main.py
├── data/
├── model_artifacts/
│   ├── selected_model.joblib
│   └── selected_model.json
├── results/
├── scripts/
├── tests/
├── .env.example
├── .gitignore
├── .dockerignore
├── Dockerfile
├── requirements.txt
├── requirements-deploy.txt
└── README.md
```

## Local Installation

Python 3.13 and Tesseract OCR are required.

Clone the repository:

```bash
git clone https://github.com/Sidhvi03/MDC-Project-AI-Based-Document-Verification-Anomly-Detection.git
cd MDC-Project-AI-Based-Document-Verification-Anomly-Detection
```

Create a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Install Tesseract OCR separately and ensure it is available to the application.

Configure administrator authentication:

```powershell
python -m scripts.setup_admin
```

Run the application:

```powershell
python -m app.main
```

Open the local address displayed in the terminal.

## Automated Testing

Run the regression test suite:

```powershell
python -m unittest discover -s tests -v
```

The final local development baseline passed all 197 automated tests.

Some research and data-dependent tests may require additional local datasets that are not distributed with this repository.

## Deployment

The application includes a Docker configuration for deployment using Gunicorn and Tesseract OCR.

Production authentication credentials and secret keys must be configured through environment variables.

The deployed application must use secure cookies when accessed over HTTPS.

Local SQLite storage on an ephemeral hosting instance is not suitable for permanent invoice retention.

## Security and Data Privacy

- Administrator passwords are stored as hashes.
- Authentication credentials are configured outside the source code.
- Protected application routes require authentication.
- Login attempts are rate-limited.
- Forms use CSRF protection.
- Audit CSV exports include formula-injection protection.
- Private invoices, local databases, credentials, and research datasets are excluded from the public repository.

## Limitations

- OCR performance depends on image quality and invoice layout.
- Synthetic classification results may not generalize to real-world fraud.
- Independent real-world fraud detection accuracy has not been established.
- Multi-page PDF processing is currently limited to the first page.
- Anomaly detection is a supplementary review mechanism.
- Automated verification does not replace human financial or document review.

## Future Scope

- Multi-page invoice processing
- Independent real-world dataset evaluation
- Improved extraction across diverse invoice layouts
- Persistent production database and document storage
- Enhanced anomaly detection
- Role-based access control
- Integration with accounting and enterprise systems

## Academic Project

Developed as an academic project exploring artificial intelligence, document verification, duplicate invoice detection, explainable machine learning, and secure web application development.