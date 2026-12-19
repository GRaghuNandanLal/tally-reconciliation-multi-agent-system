"""Fictional vendors, buyer and SKU catalog.

All names are invented for this demo. Every generated PDF also carries a
"synthetic document" footer.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from datagen.formatting import DateStyle, NumberStyle


def _iban(country: str, bban: str) -> str:
    """Build a checksum-valid IBAN (ISO 13616 mod-97) from a country code and BBAN."""
    rearranged = bban + country + "00"
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    check = 98 - int(numeric) % 97
    raw = f"{country}{check:02d}{bban}"
    return " ".join(raw[i : i + 4] for i in range(0, len(raw), 4))


@dataclass(frozen=True)
class BankDetails:
    lines: tuple[str, ...]
    """Printed lines, e.g. ``("Bank: ...", "A/c No: 50200012345678", "IFSC: ...")``."""
    account_value: str
    """The sensitive value the intake redactor must remove."""
    kind: str  # "bank_account" | "iban"


def _iban_bank(bank: str, country: str, bban: str, extra: str) -> BankDetails:
    iban = _iban(country, bban)
    return BankDetails((f"Bank: {bank}", f"IBAN: {iban}", extra), iban, "iban")


@dataclass(frozen=True)
class Vendor:
    id: str
    name: str
    address: tuple[str, ...]
    country: str
    currency: str
    tax_id_label: str
    tax_id: str
    tax_label: str
    tax_rate: Decimal  # percent
    invoice_template: str
    number_style: NumberStyle
    date_style: DateStyle
    invoice_number_format: str  # str.format with {n} and {year}
    categories: tuple[str, ...]
    bank: BankDetails


@dataclass(frozen=True)
class Buyer:
    name: str
    address: tuple[str, ...]
    tax_id: str
    po_prefix: str
    grn_prefix: str


BUYER = Buyer(
    name="Harborview Assembly Pvt. Ltd.",
    address=("Plot 14, Phase II Industrial Area", "Pune, Maharashtra 411026", "India"),
    tax_id="27AAHCH4821K1Z6",
    po_prefix="PO",
    grn_prefix="GRN",
)

VENDORS: tuple[Vendor, ...] = (
    Vendor(
        id="kaveri",
        name="Kaveri Industrial Supplies Pvt. Ltd.",
        address=("22 Peenya 2nd Stage", "Bengaluru, Karnataka 560058", "India"),
        country="IN", currency="INR", tax_id_label="GSTIN", tax_id="29AAKCK7731M1Z2",
        tax_label="GST", tax_rate=Decimal("18"), invoice_template="gst",
        number_style=NumberStyle.INDIAN, date_style=DateStyle.DMY_MON,
        invoice_number_format="KIS/{year}/{n:04d}", categories=("fasteners", "tools"),
        bank=BankDetails(("Bank: Cauvery Co-operative Bank", "A/c No: 50200014736291",
                          "IFSC: CCBL0000412"), "50200014736291", "bank_account"),
    ),
    Vendor(
        id="sahyadri",
        name="Sahyadri Packaging Solutions LLP",
        address=("Gat No. 311, Chakan MIDC", "Pune, Maharashtra 410501", "India"),
        country="IN", currency="INR", tax_id_label="GSTIN", tax_id="27ABDFS9014Q1Z8",
        tax_label="GST", tax_rate=Decimal("18"), invoice_template="gst",
        number_style=NumberStyle.INDIAN, date_style=DateStyle.DMY_SLASH,
        invoice_number_format="SPS-{n:05d}", categories=("packaging",),
        bank=BankDetails(("Bank: Western Ghats Bank Ltd", "Account Number: 001105029934",
                          "IFSC: WGBL0001105"), "001105029934", "bank_account"),
    ),
    Vendor(
        id="indus",
        name="Indus Electricals & Controls Pvt. Ltd.",
        address=("B-41 Okhla Industrial Estate", "New Delhi 110020", "India"),
        country="IN", currency="INR", tax_id_label="GSTIN", tax_id="07AACCI5502R1ZK",
        tax_label="GST", tax_rate=Decimal("18"), invoice_template="classic",
        number_style=NumberStyle.INDIAN, date_style=DateStyle.DMY_SLASH,
        invoice_number_format="IEC/INV/{n:05d}", categories=("electrical",),
        bank=BankDetails(("Bank: Yamuna Commercial Bank", "A/c No.: 39871204556",
                          "IFSC: YCBK0000271"), "39871204556", "bank_account"),
    ),
    Vendor(
        id="brightline",
        name="Brightline Packaging LLC",
        address=("4410 Commerce Parkway", "Columbus, OH 43219", "USA"),
        country="US", currency="USD", tax_id_label="EIN", tax_id="81-4429170",
        tax_label="Sales Tax", tax_rate=Decimal("7.25"), invoice_template="modern",
        number_style=NumberStyle.WESTERN, date_style=DateStyle.LONG_US,
        invoice_number_format="BL-{year}-{n:05d}", categories=("packaging",),
        bank=BankDetails(("Bank: Great Lakes Commerce Bank", "Account No: 7720419385",
                          "Routing (ABA): 041215663"), "7720419385", "bank_account"),
    ),
    Vendor(
        id="cobalt",
        name="Cobalt Ridge Tooling Inc.",
        address=("901 Foundry Road", "Cleveland, OH 44114", "USA"),
        country="US", currency="USD", tax_id_label="EIN", tax_id="34-2219087",
        tax_label="Sales Tax", tax_rate=Decimal("8"), invoice_template="modern",
        number_style=NumberStyle.WESTERN, date_style=DateStyle.ISO,
        invoice_number_format="CRT{n:06d}", categories=("tools", "fasteners"),
        bank=BankDetails(("Bank: Lakeshore National Bank", "Account Number: 4401938827",
                          "Routing: 044000037"), "4401938827", "bank_account"),
    ),
    Vendor(
        id="pinecrest",
        name="Pinecrest Lab Supply Co.",
        address=("75 Research Drive", "Durham, NC 27709", "USA"),
        country="US", currency="USD", tax_id_label="EIN", tax_id="56-1180342",
        tax_label="Sales Tax", tax_rate=Decimal("0"), invoice_template="classic",
        number_style=NumberStyle.WESTERN, date_style=DateStyle.DMY_SLASH,
        invoice_number_format="PLS-{n:05d}", categories=("lab", "safety"),
        bank=BankDetails(("Bank: Piedmont Savings Bank", "Account #: 2093381156",
                          "Routing: 053101121"), "2093381156", "bank_account"),
    ),
    Vendor(
        id="elbtal",
        name="Elbtal Präzisionsteile GmbH",
        address=("Hafenstraße 18", "01067 Dresden", "Deutschland"),
        country="DE", currency="EUR", tax_id_label="USt-IdNr.", tax_id="DE318845702",
        tax_label="MwSt.", tax_rate=Decimal("19"), invoice_template="european",
        number_style=NumberStyle.EUROPEAN, date_style=DateStyle.DMY_DOT,
        invoice_number_format="RE-{year}-{n:05d}", categories=("fasteners", "tools"),
        bank=_iban_bank("Sächsische Gewerbebank", "DE", "850500000221048836", "BIC: SGBADE8DXXX"),
    ),
    Vendor(
        id="moselwerk",
        name="Moselwerk Elektrotechnik AG",
        address=("Uferweg 7", "54290 Trier", "Deutschland"),
        country="DE", currency="EUR", tax_id_label="USt-IdNr.", tax_id="DE297731045",
        tax_label="MwSt.", tax_rate=Decimal("19"), invoice_template="european",
        number_style=NumberStyle.EUROPEAN, date_style=DateStyle.DMY_DOT,
        invoice_number_format="MW{n:06d}", categories=("electrical", "safety"),
        bank=_iban_bank("Mosel-Saar Kreditbank", "DE", "585600130004417729", "BIC: MSKBDE55XXX"),
    ),
    Vendor(
        id="thamesgate",
        name="Thamesgate Safety Products Ltd",
        address=("Unit 6, Riverside Trading Estate", "Dartford DA1 5PS", "United Kingdom"),
        country="GB", currency="GBP", tax_id_label="VAT Reg No", tax_id="GB 284 1930 57",
        tax_label="VAT", tax_rate=Decimal("20"), invoice_template="classic",
        number_style=NumberStyle.WESTERN, date_style=DateStyle.DMY_SLASH,
        invoice_number_format="TSP{n:05d}", categories=("safety",),
        bank=_iban_bank(
            "Medway Mercantile Bank", "GB", "MDWY40512231784456", "Sort code: 40-51-22"
        ),
    ),
    Vendor(
        id="northfell",
        name="Northfell Office & Lab Ltd",
        address=("3 Granary Court", "Leeds LS1 4AP", "United Kingdom"),
        country="GB", currency="GBP", tax_id_label="VAT Reg No", tax_id="GB 301 4471 22",
        tax_label="VAT", tax_rate=Decimal("20"), invoice_template="modern",
        number_style=NumberStyle.WESTERN, date_style=DateStyle.DMY_MON,
        invoice_number_format="NF/{year}/{n:04d}", categories=("lab", "office"),
        bank=_iban_bank("Pennine Savings Bank", "GB", "PNSB20984411902837", "Sort code: 20-98-44"),
    ),
)  # fmt: skip

VENDORS_BY_ID = {v.id: v for v in VENDORS}

# Rough price multiplier from the catalog's USD base price to each currency.
CURRENCY_FACTOR: dict[str, Decimal] = {
    "USD": Decimal("1"),
    "INR": Decimal("83"),
    "EUR": Decimal("0.92"),
    "GBP": Decimal("0.79"),
}


@dataclass(frozen=True)
class CatalogItem:
    sku: str
    description: str
    uom: str
    base_price_usd: Decimal
    fractional_qty: bool = False  # sold by kg / m: quantities like 12.5


def _items(category: str, rows: list[tuple[str, str, str, str]]) -> tuple[CatalogItem, ...]:
    return tuple(
        CatalogItem(sku=sku, description=desc, uom=uom, base_price_usd=Decimal(price),
                    fractional_qty=uom in {"kg", "m"})
        for sku, desc, uom, price in rows
    )  # fmt: skip


CATALOG: dict[str, tuple[CatalogItem, ...]] = {
    "fasteners": _items("fasteners", [
        ("FST-1001", "Hex bolt M8 x 40 mm, zinc plated", "box", "6.40"),
        ("FST-1002", "Hex nut M8, grade 8, zinc plated", "box", "3.10"),
        ("FST-1010", "Socket cap screw M6 x 25 mm, stainless A2", "box", "8.75"),
        ("FST-1022", "Flat washer M10, DIN 125", "box", "2.20"),
        ("FST-1031", "Threaded rod M12 x 1 m, galvanised", "pcs", "4.95"),
        ("FST-1040", "Self-tapping screw 4.2 x 19 mm", "box", "5.60"),
        ("FST-1055", "Spring lock washer M8", "box", "1.85"),
        ("FST-1060", "Steel wire, annealed 2 mm", "kg", "3.30"),
        ("FST-1071", "Rivet nut M5, aluminium", "box", "11.20"),
        ("FST-1088", "Anchor bolt 12 x 100 mm", "pcs", "1.45"),
    ]),
    "tools": _items("tools", [
        ("TLS-2001", "HSS drill bit set, 19 pcs", "set", "24.90"),
        ("TLS-2014", "Torque wrench 1/2 in, 40-200 Nm", "pcs", "89.00"),
        ("TLS-2020", "Carbide end mill 10 mm, 4 flute", "pcs", "32.50"),
        ("TLS-2033", "Digital vernier caliper 150 mm", "pcs", "27.80"),
        ("TLS-2041", "Cutting disc 115 x 1.0 mm", "box", "14.60"),
        ("TLS-2050", "Tap and die set M3-M12", "set", "46.00"),
        ("TLS-2066", "Bench vice 150 mm jaw", "pcs", "64.25"),
        ("TLS-2072", "Hacksaw blade 300 mm, bi-metal", "box", "9.90"),
    ]),
    "packaging": _items("packaging", [
        ("PKG-3001", "Corrugated carton 5-ply 400x300x300 mm", "pcs", "1.15"),
        ("PKG-3008", "Stretch wrap film 500 mm x 23 micron", "roll", "12.40"),
        ("PKG-3012", "BOPP tape 48 mm x 65 m, clear", "roll", "1.05"),
        ("PKG-3020", "Bubble wrap roll 1 m x 50 m", "roll", "18.90"),
        ("PKG-3025", "Wooden pallet 1200 x 1000 mm, heat treated", "pcs", "14.00"),
        ("PKG-3031", "PET strapping 16 mm", "kg", "2.35"),
        ("PKG-3040", "Foam corner protector 50 mm", "box", "7.70"),
        ("PKG-3052", "Desiccant pouch 50 g", "box", "6.10"),
    ]),
    "electrical": _items("electrical", [
        ("ELC-4001", "Copper cable 2.5 sq mm, FR, 90 m coil", "coil", "38.50"),
        ("ELC-4007", "MCB 32 A, single pole, C curve", "pcs", "4.20"),
        ("ELC-4015", "Contactor 25 A, 230 V coil", "pcs", "21.75"),
        ("ELC-4022", "Proximity sensor M18, PNP NO", "pcs", "17.40"),
        ("ELC-4030", "Cable tie 300 x 4.8 mm, nylon", "box", "3.60"),
        ("ELC-4038", "Terminal block 4 sq mm, DIN rail", "box", "12.90"),
        ("ELC-4046", "LED panel light 36 W", "pcs", "15.80"),
        ("ELC-4051", "PVC conduit 25 mm", "m", "0.62"),
        ("ELC-4060", "Emergency stop push button 40 mm", "pcs", "9.35"),
    ]),
    "safety": _items("safety", [
        ("SAF-5001", "Safety helmet, ratchet, white", "pcs", "6.80"),
        ("SAF-5009", "Nitrile gloves, size L", "box", "8.40"),
        ("SAF-5014", "Safety goggles, anti-fog", "pcs", "3.95"),
        ("SAF-5020", "Hi-vis vest, class 2", "pcs", "4.60"),
        ("SAF-5027", "Ear plugs, corded", "box", "16.20"),
        ("SAF-5033", "Safety shoes, steel toe, size 9", "pair", "38.00"),
        ("SAF-5041", "First aid kit, 50 person", "pcs", "44.50"),
        ("SAF-5048", "Floor marking tape 50 mm, yellow", "roll", "7.25"),
    ]),
    "lab": _items("lab", [
        ("LAB-6002", "Borosilicate beaker 500 ml", "pcs", "5.40"),
        ("LAB-6010", "Nitrile lab gloves, powder free, M", "box", "9.10"),
        ("LAB-6015", "pH buffer solution 7.00, 500 ml", "bottle", "12.60"),
        ("LAB-6021", "Microcentrifuge tubes 1.5 ml", "pack", "14.30"),
        ("LAB-6030", "Isopropyl alcohol 99%, 5 L", "can", "31.00"),
        ("LAB-6036", "Filter paper grade 1, 110 mm", "pack", "8.80"),
        ("LAB-6044", "Pipette tips 200 ul, racked", "pack", "19.50"),
    ]),
    "office": _items("office", [
        ("OFF-7001", "A4 copier paper 80 gsm", "ream", "4.30"),
        ("OFF-7006", "Lever arch file A4", "pcs", "2.10"),
        ("OFF-7012", "Whiteboard marker, assorted", "pack", "5.90"),
        ("OFF-7019", "Thermal label roll 100 x 150 mm", "roll", "6.75"),
        ("OFF-7024", "Toner cartridge, black, high yield", "pcs", "72.00"),
    ]),
}  # fmt: skip
