# ruff: noqa: E501  (the transcript keeps one speaker turn per line)
"""Generate the SYNTHETIC sample documents in data/sample/.

Everything here is invented: "Northbrook Family Clinic" is a fictional organisation and the
brief, meeting notes and transcript were written for this repository. The script writes:

* synthetic_brief.pdf            - digital project brief (3 pages, has a text layer)
* synthetic_brief_scanned.pdf    - the same pages rendered to images, rotated, blurred and
                                   noised, saved as an image-only PDF (needs OCR)
* synthetic_meeting_transcript.txt - follow-up workshop transcript
* ../eval/ocr_ground_truth.json  - per-page text of the digital PDF (OCR reference)

Usage:  python scripts/make_samples.py   (needs the dev extra for fpdf2)
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
import pdfplumber
from fpdf import FPDF

from reqrag.ingest.ocr import render_pdf_page, rotate

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data" / "sample"
EVAL_DIR = ROOT / "data" / "eval"

BANNER = "SYNTHETIC SAMPLE - Northbrook Family Clinic is a fictional organisation."

# Each page is a list of (kind, text) items. kind: title | h | p | bullet
PAGES: list[list[tuple[str, str]]] = [
    [
        ("title", "Clinic Appointment Portal - Project Brief"),
        ("p", BANNER),
        ("h", "1. Background"),
        (
            "p",
            "Northbrook Family Clinic runs three outpatient rooms and currently takes bookings "
            "by phone. The front desk keeps appointments in a paper register, which leads to "
            "double bookings and long phone queues on Monday mornings.",
        ),
        ("h", "2. Goals"),
        (
            "p",
            "The clinic wants to move booking online, reduce missed appointments and give "
            "doctors a clear view of their day.",
        ),
        ("h", "3. Functional Needs"),
        (
            "bullet",
            "Patients must be able to register an account using their mobile number and "
            "email address.",
        ),
        (
            "bullet",
            "Patients must be able to book an appointment with a chosen doctor for an "
            "available time slot.",
        ),
        (
            "bullet",
            "Patients should be able to cancel or reschedule an appointment up to 2 hours "
            "before it starts.",
        ),
        ("bullet", "The system shall send an SMS reminder 24 hours before each appointment."),
        (
            "bullet",
            "Receptionists need to be able to book appointments on behalf of patients who "
            "call the clinic.",
        ),
        ("bullet", "Doctors want to see their daily schedule on a tablet."),
        (
            "bullet",
            "The clinic manager would like a monthly report of no-shows per doctor, exported "
            "to CSV.",
        ),
    ],
    [
        ("h", "4. Quality Expectations"),
        ("p", "The portal should be fast and user-friendly."),
        (
            "p",
            "Search results for available slots must load within 2 seconds for 95% of "
            "requests. The system must support at least 200 concurrent users during the "
            "Monday morning peak.",
        ),
        (
            "p",
            "All patient data must be encrypted at rest and in transit. Staff accounts shall "
            "use two-factor authentication.",
        ),
        ("p", "The portal shall be available 99.5% of the time between 07:00 and 21:00."),
        ("p", "Nightly backups should be kept for 30 days and restored as appropriate."),
        ("p", "The booking pages must meet WCAG 2.1 AA accessibility guidelines."),
        ("p", "The system must comply with applicable data protection regulations."),
        ("p", "Failed SMS deliveries shall be handled appropriately."),
        ("h", "5. Kick-off Meeting Notes (12 May 2026)"),
        ("p", "Attendees: clinic manager, two receptionists, Dr. Rao, IT contractor."),
        (
            "bullet",
            "The clinic manager explained that the paper register will be retired once the "
            "portal is live.",
        ),
        ("bullet", "Receptionists said the current phone queue is the biggest complaint."),
        (
            "bullet",
            "Dr. Rao asked about referral letters; the team agreed that patients should be "
            "able to upload PDF referral letters up to 10 MB.",
        ),
        ("bullet", "The IT contractor noted that the clinic has no in-house servers."),
        ("bullet", "Online payment is out of scope for the first release."),
        ("bullet", "Next meeting: 19 May 2026."),
    ],
    [
        ("h", "6. Constraints and Open Questions"),
        ("p", "The budget for the first release is fixed."),
        (
            "p",
            "The system will integrate with the existing SMS gateway provided by the "
            "clinic's telecom vendor.",
        ),
        ("p", "Patients' visit history must be retained for 7 years."),
        ("p", "It is not yet decided whether doctors can override booked slots."),
        ("p", "Open question: should reminders also go out by email?"),
    ],
]

TRANSCRIPT = """\
SYNTHETIC SAMPLE TRANSCRIPT - all people and the clinic are fictional.
Workshop: appointment portal follow-up, 19 May 2026

Asha (Receptionist): Most of our calls are people asking to move their appointment. We need to be able to see all bookings for the day on one screen.

Dr. Rao (Doctor): I would like to block out time slots for home visits.

Meera (Clinic manager): The portal must send a confirmation email after every booking.

Asha (Receptionist): Patients also want to join a waiting list when a doctor is fully booked.

Vikram (IT contractor): The system should log every login attempt with a timestamp and IP address.

Vikram (IT contractor): Sessions must time out after 15 minutes of inactivity.

Meera (Clinic manager): It would be nice if it looked modern.

Dr. Rao (Doctor): Can we print the day list?

Meera (Clinic manager): Yes, doctors need to print the day list as a PDF.

Asha (Receptionist): The waiting room screen is broken again.

Vikram (IT contractor): I'll send the hosting quote by Friday.

Meera (Clinic manager): The patient pages should support Hindi and English.
"""

# Degradation applied per page of the "scanned" copy: (rotation degrees, noise sigma)
SCAN_SETTINGS = [(2.0, 9.0), (-3.0, 9.0), (3.5, 9.0)]
SCAN_DPI = 150


def write_brief(path: Path) -> None:
    pdf = FPDF(format="A4")
    pdf.set_margins(20, 20, 20)
    pdf.set_auto_page_break(auto=False)
    for items in PAGES:
        pdf.add_page()
        for kind, text in items:
            if kind == "title":
                pdf.set_font("Helvetica", "B", 17)
                pdf.multi_cell(0, 10, text, new_x="LMARGIN", new_y="NEXT")
                pdf.ln(2)
            elif kind == "h":
                pdf.ln(3)
                pdf.set_font("Helvetica", "B", 13)
                pdf.multi_cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
                pdf.ln(1)
            elif kind == "bullet":
                pdf.set_font("Helvetica", "", 11)
                pdf.multi_cell(0, 6, "- " + text, new_x="LMARGIN", new_y="NEXT")
                pdf.ln(1.5)
            else:
                pdf.set_font("Helvetica", "", 11)
                pdf.multi_cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
                pdf.ln(2.5)
    pdf.output(str(path))


def degrade(page: np.ndarray, angle: float, noise_sigma: float, rng: np.random.Generator):
    """Make a clean render look like a mediocre office scan."""
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    # Uneven lighting: the paper gets darker towards one corner.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shading = 1.0 - 0.18 * (xx / w) * (yy / h)
    gray = gray * shading * 0.96
    gray = cv2.GaussianBlur(gray, (0, 0), 0.8)
    gray = gray + rng.normal(0.0, noise_sigma, gray.shape)
    speckle = rng.random(gray.shape)
    gray[speckle < 0.0015] = 30.0
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    return rotate(gray, angle, border_value=235)


def write_scanned(source_pdf: Path, path: Path, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    pdf = FPDF(format="A4")
    for index, (angle, sigma) in enumerate(SCAN_SETTINGS):
        page = render_pdf_page(source_pdf, index, dpi=SCAN_DPI)
        scan = degrade(page, angle, sigma, rng)
        ok, buffer = cv2.imencode(".jpg", scan, [cv2.IMWRITE_JPEG_QUALITY, 55])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        pdf.add_page()
        pdf.image(io.BytesIO(buffer.tobytes()), x=0, y=0, w=210, h=297)
    pdf.output(str(path))


def write_ground_truth(source_pdf: Path, path: Path) -> None:
    with pdfplumber.open(source_pdf) as pdf:
        pages = [
            {"page": i + 1, "angle": SCAN_SETTINGS[i][0], "text": page.extract_text() or ""}
            for i, page in enumerate(pdf.pages)
        ]
    payload = {
        "source": "data/sample/synthetic_brief.pdf (text layer, extracted with pdfplumber)",
        "scanned_copy": "data/sample/synthetic_brief_scanned.pdf",
        "scan_dpi": SCAN_DPI,
        "pages": pages,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    brief = SAMPLE_DIR / "synthetic_brief.pdf"
    scanned = SAMPLE_DIR / "synthetic_brief_scanned.pdf"
    transcript = SAMPLE_DIR / "synthetic_meeting_transcript.txt"
    write_brief(brief)
    write_scanned(brief, scanned)
    transcript.write_bytes(TRANSCRIPT.encode("utf-8"))
    write_ground_truth(brief, EVAL_DIR / "ocr_ground_truth.json")
    for path in (brief, scanned, transcript):
        print(f"{path.relative_to(ROOT)}: {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
