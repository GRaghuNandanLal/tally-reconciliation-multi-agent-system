"""Does this environment read an image? Run inside the production container by CI.

Uses only what the container ships: Pillow draws a page, the app's reader reads it back.
"""

import io

from PIL import Image, ImageDraw, ImageFont

from tally_recon.documents.base import DocumentLimits
from tally_recon.documents.reader import read_document

LINES = ("INVOICE INV-20417", "Steel bracket 40 pcs 12.75 510.00", "Total due 510.00 USD")

page = Image.new("L", (1240, 1754), 255)
for i, line in enumerate(LINES):
    ImageDraw.Draw(page).text((120, 200 + 90 * i), line, fill=0, font=ImageFont.load_default(36))
png = io.BytesIO()
page.save(png, "PNG")

text = read_document(png.getvalue(), DocumentLimits(5_000_000, 10, 60_000)).text
missing = [line for line in LINES if line not in text]
if missing:
    raise SystemExit(f"OCR did not read {missing}; got: {text!r}")
print("OCR works in this environment")
