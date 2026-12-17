import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

USER_AGENT = "Mozilla/5.0 (compatible; rbi-rag-corpus-builder/1.0; academic assignment)"
HEADERS = {"User-Agent": USER_AGENT}

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# 13 authoritative RBI regulatory documents on Indian Digital Payments & Lending.
# Includes real superseded circular pairs:
#   1. RBI_DL_2022 (Sep 2022) -> SUPERSEDED BY RBI_DL_2025 (May 2025)
#   2. RBI_DLG_2023 (Jun 2023) -> SUPERSEDED BY RBI_DL_2025 (May 2025)
#   3. RBI_OFFLINE_2022 (Jan 2022) is NOT superseded: RBI updated it in place (latest Dec 2024),
#      so it stays active; RBI_OFFLINE_2024 is the amending circular.
SOURCES = [
    {
        "doc_id": "RBI_DL_2022",
        "title": "Guidelines on Digital Lending (2022)",
        "circular_no": "RBI/2022-23/111 (DOR.CRE.REC.66/21.07.001/2022-23)",
        "issuer": "Reserve Bank of India",
        "date": "2022-09-02",
        "category": "Digital Lending",
        "status": "superseded",
        "superseded_by": "RBI_DL_2025",
        "supersession_note": "Repealed and consolidated into Reserve Bank of India (Digital Lending) Directions, 2025 dated May 8, 2025.",
        "url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12382",
        "source_type": "html",
    },
    {
        "doc_id": "RBI_DLG_2023",
        "title": "Guidelines on Default Loss Guarantee (DLG) in Digital Lending (2023)",
        "circular_no": "RBI/2023-24/41 (DOR.CRE.REC.21/21.07.001/2023-24)",
        "issuer": "Reserve Bank of India",
        "date": "2023-06-08",
        "category": "Digital Lending",
        "status": "superseded",
        "superseded_by": "RBI_DL_2025",
        "supersession_note": "Repealed and consolidated into Reserve Bank of India (Digital Lending) Directions, 2025 dated May 8, 2025.",
        "url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12514",
        "source_type": "html",
    },
    {
        "doc_id": "RBI_DL_2025",
        "title": "Reserve Bank of India (Digital Lending) Directions, 2025",
        "circular_no": "RBI/2025-26/36 (DOR.STR.REC.19/21.07.001/2025-26)",
        "issuer": "Reserve Bank of India",
        "date": "2025-05-08",
        "category": "Digital Lending",
        "status": "active",
        "superseded_by": None,
        "supersession_note": "Consolidates and repeals Sep 2, 2022 Digital Lending Guidelines and Jun 8, 2023 DLG Guidelines; adds multi-lender DLA transparency, 1-day minimum cooling-off period, and CIMS public directory reporting.",
        "url": "https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=12848",
        "source_type": "html",
    },
    {
        "doc_id": "RBI_KFS_2024",
        "title": "Key Facts Statement (KFS) for Loans & Advances",
        "circular_no": "RBI/2024-25/18 (DOR.STR.REC.13/13.03.00/2024-25)",
        "issuer": "Reserve Bank of India",
        "date": "2024-04-15",
        "category": "Digital Lending",
        "status": "active",
        "superseded_by": None,
        "supersession_note": None,
        "url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12663",
        "source_type": "html",
    },
    {
        "doc_id": "RBI_PA_2025",
        "title": "Master Direction on Regulation of Payment Aggregator (PA)",
        "circular_no": "RBI/DPSS/2025-26/141 (CO.DPSS.POLC.No.S-633/02-14-008/2025-26)",
        "issuer": "Reserve Bank of India",
        "date": "2025-09-15",
        "category": "Digital Payments",
        "status": "active",
        "superseded_by": None,
        "supersession_note": None,
        "url": "https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=12896",
        "source_type": "html",
    },
    {
        "doc_id": "RBI_PPI_2021",
        "title": "Master Directions on Prepaid Payment Instruments (PPIs), 2021",
        "circular_no": "RBI/DPSS/2021-22/82 (CO.DPSS.POLC.No.S-479/02.14.006/2021-22)",
        "issuer": "Reserve Bank of India",
        "date": "2021-08-27",
        "category": "Digital Payments",
        "status": "active",
        "superseded_by": None,
        "supersession_note": None,
        "url": "https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=12156",
        "source_type": "html",
    },
    {
        "doc_id": "RBI_CARDS_2022",
        "title": "Master Direction – Credit Card and Debit Card – Issuance and Conduct Directions, 2022",
        "circular_no": "RBI/2022-23/92 (DoR.AUT.REC.No.27/24.01.041/2022-23)",
        "issuer": "Reserve Bank of India",
        "date": "2024-03-07",
        "category": "Digital Payments",
        "status": "active",
        "superseded_by": None,
        "supersession_note": None,
        "url": "https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=12300",
        "source_type": "html",
    },
    {
        "doc_id": "RBI_CARDS_FAQ_PDF",
        "title": "FAQs on Master Direction – Credit Card and Debit Card – Issuance and Conduct Directions, 2022",
        "circular_no": "RBI CommonMan FAQ PDF",
        "issuer": "Reserve Bank of India",
        "date": "2024-03-07",
        "category": "Digital Payments",
        "status": "active",
        "superseded_by": None,
        "supersession_note": None,
        "url": "https://www.rbi.org.in/commonman/Upload/English/FAQs/PDFs/FAQMDCreditCardandDebitCard.pdf",
        "source_type": "pdf",
    },
    {
        "doc_id": "RBI_DPSC_2021",
        "title": "Master Direction on Digital Payment Security Controls",
        "circular_no": "RBI/2020-21/74 (DoS.CO.CSITE.SEC.No.1852/31.01.015/2020-21)",
        "issuer": "Reserve Bank of India",
        "date": "2021-02-18",
        "category": "Digital Payments Security",
        "status": "active",
        "superseded_by": None,
        "supersession_note": None,
        "url": "https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=12032",
        "source_type": "html",
    },
    {
        "doc_id": "RBI_CYBER_PSO_2024",
        "title": "Master Directions on Cyber Resilience and Digital Payment Security Controls for non-bank PSOs",
        "circular_no": "RBI/DPSS/2024-25/123 (CO.DPSS.OVRST.No.S447/06-26-002/2024-25)",
        "issuer": "Reserve Bank of India",
        "date": "2024-07-30",
        "category": "Digital Payments Security",
        "status": "active",
        "superseded_by": None,
        "supersession_note": None,
        "url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12715",
        "source_type": "html",
    },
    {
        "doc_id": "RBI_COFT_2023",
        "title": "Card-on-File Tokenisation (CoFT) – Enabling Tokenisation through Card Issuing Banks",
        "circular_no": "RBI/2023-24/91 (CO.DPSS.POLC.No.S-919/02-14-003/2023-24)",
        "issuer": "Reserve Bank of India",
        "date": "2023-12-20",
        "category": "Digital Payments",
        "status": "active",
        "superseded_by": None,
        "supersession_note": None,
        "url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12573",
        "source_type": "html",
    },
    {
        "doc_id": "RBI_OFFLINE_2022",
        "title": "Framework for Facilitating Small Value Digital Payments in Offline Mode (2022)",
        "circular_no": "RBI/2021-22/146 (CO.DPSS.POLC.No.S1264/02-14-003/2021-2022)",
        "issuer": "Reserve Bank of India",
        "date": "2022-01-03",
        "category": "Digital Payments",
        "status": "active",
        "superseded_by": None,
        "supersession_note": "Updated in-place on Aug 24, 2023 and Dec 4, 2024 (see RBI_OFFLINE_2024).",
        "url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12215",
        "source_type": "html",
    },
    {
        "doc_id": "RBI_OFFLINE_2024",
        "title": "Amendment to Framework for Facilitating Small Value Digital Payments in Offline Mode (UPI Lite)",
        "circular_no": "RBI/2024-25/94 (CO.DPSS.POLC.No.S-942/02-14-003/2024-25)",
        "issuer": "Reserve Bank of India",
        "date": "2024-12-04",
        "category": "Digital Payments",
        "status": "active",
        "superseded_by": None,
        "supersession_note": "Amends offline small-value digital payment limits for UPI Lite.",
        "url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12752",
        "source_type": "html",
    },
    {
        "doc_id": "RBI_EMANDATE_2023",
        "title": "Processing of e-mandates for recurring transactions (Limit Enhancement)",
        "circular_no": "RBI/2023-24/88 (CO.DPSS.POLC.No.S-882/02.14.003/2023-24)",
        "issuer": "Reserve Bank of India",
        "date": "2023-12-12",
        "category": "Digital Payments",
        "status": "active",
        "superseded_by": None,
        "supersession_note": None,
        "url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12570",
        "source_type": "html",
    },
]


def inspect_html_complications(html_text: str):
    soup = BeautifulSoup(html_text, "html.parser")
    # RBI puts main content in table.tablebg or div#doublescroll
    main_node = soup.find("table", class_="tablebg") or soup.find("div", id="doublescroll") or soup.body
    tables = main_node.find_all("table") if main_node else []
    nested_tables = sum(1 for t in tables if t.find("table") is not None)
    sup_tags = len(main_node.find_all("sup")) if main_node else 0
    text = main_node.get_text("\n", strip=True) if main_node else ""
    complications = []
    if len(soup.find_all("nav")) > 0 or "Skip to main content" in html_text or "Accessibility Statement" in html_text:
        complications.append("Repeated site navigation headers, breadcrumbs, and RBI footer boilerplate")
    if len(tables) >= 2:
        complications.append(f"Embedded HTML tables ({len(tables)} tables, {nested_tables} nested layout/data tables)")
    if sup_tags >= 3:
        complications.append(f"Inline superscript footnote markers ({sup_tags} <sup> tags) requiring footnote disambiguation")
    if "repealed" in text.lower() or "superseded" in text.lower() or "withdrawn" in text.lower():
        complications.append("Top-of-page repeal/supersession banner that must be parsed into document metadata")
    if re.search(r"Annex|Appendix|Schedule", text, re.I):
        complications.append("Multi-part Annexures/Appendices with dense schedules and tabular templates")
    return text, complications


def main():
    downloaded = []
    total_pages = 0
    for src in SOURCES:
        doc_id = src["doc_id"]
        print(f"Fetching {doc_id} ({src['source_type']}) ...")
        try:
            resp = requests.get(src["url"], headers=HEADERS, timeout=30)
            resp.raise_for_status()
            record = dict(src)
            if src["source_type"] == "pdf":
                if not resp.content.startswith(b"%PDF"):
                    raise ValueError("Not a valid PDF response")
                pdf_path = RAW_DIR / f"{doc_id}.pdf"
                pdf_path.write_bytes(resp.content)
                reader = PdfReader(str(pdf_path))
                n_pages = len(reader.pages)
                full_text = "\n".join((p.extract_text() or "") for p in reader.pages)
                record["local_file"] = f"data/raw/{doc_id}.pdf"
                record["pages"] = n_pages
                record["char_count"] = len(full_text)
                record["word_count"] = len(full_text.split())
                record["file_size_kb"] = round(len(resp.content) / 1024, 1)
                record["parsing_complications"] = [
                    "PDF page headers and footers ('Page X') repeated on every page",
                    "Q&A numbering wrapped across page boundaries",
                ]
            else:
                html_path = RAW_DIR / f"{doc_id}.html"
                html_path.write_text(resp.text, encoding="utf-8")
                clean_text, complications = inspect_html_complications(resp.text)
                # Standard A4 regulatory circular density ~2,400 chars (~380 words) per page
                est_pages = max(1, round(len(clean_text) / 2400))
                record["local_file"] = f"data/raw/{doc_id}.html"
                record["pages"] = est_pages
                record["char_count"] = len(clean_text)
                record["word_count"] = len(clean_text.split())
                record["file_size_kb"] = round(len(resp.content) / 1024, 1)
                record["parsing_complications"] = complications
            total_pages += record["pages"]
            downloaded.append(record)
            print(f"  -> OK: {record['pages']} pages, {record['word_count']} words, {len(record['parsing_complications'])} complications noted")
        except Exception as e:
            print(f"  !! ERROR for {doc_id}: {e}")
        time.sleep(0.3)

    meta_path = PROJECT_DIR / "data" / "corpus_metadata.json"
    meta_path.write_text(json.dumps(downloaded, indent=2), encoding="utf-8")
    print(f"\nDONE: {len(downloaded)} documents, {total_pages} total pages.")


if __name__ == "__main__":
    main()
