import json # Output format - serialization- this file creates the pipeline for build_index.py
import xml.etree.ElementTree as ET # XML parsing - turns xml strings into a tree of elements
from datetime import date # Date and time handling - for the request

import requests # Handles HTTP GET requests - fetches bytes over the network

# Use ElementTree for well formed XML, its in the standard library, gazpacho handles messier html tags etc, but could silently tolerate errors
# Rule of thumb, use requests + beutiful soup for html meant for humans and requests + ElementTree (or an API client) when scraping structeured data

TITLE = 29
PART = 1926
URL = f"https://www.ecfr.gov/api/versioner/v1/full/{date.today().isoformat()}/title-{TITLE}.xml"

# Fetching
API_BASE = "https://www.ecfr.gov/api/versioner/v1"


def latest_issue_date() -> str:
    """Ask the API for the most recent date Title 29 data exists for."""
    resp = requests.get(f"{API_BASE}/titles.json", timeout=30)
    resp.raise_for_status()
    for t in resp.json()["titles"]:
        if t["number"] == TITLE:
            return t["up_to_date_as_of"]
    raise ValueError(f"Title {TITLE} not in titles.json")


def fetch_part_xml() -> str:
    """Request just Part 1926 of Title 29 as processed XML."""
    date_str = latest_issue_date()
    print(f"Latest issue date for Title {TITLE}: {date_str}")
    url = f"{API_BASE}/full/{date_str}/title-{TITLE}.xml"
    resp = requests.get(url, params={"part": str(PART)}, timeout=120)
    resp.raise_for_status()
    return resp.text


# Parsing
def element_text(elem: ET.Element) -> str:
    """Concatenate all text inside an element to collapse whitespace"""
    parts = elem.itertext()
    return " ".join(" ".join(parts).split())

def parse_sections(xml_text: str):
    """
    eCFR XML nests DIV elements by hierarchy level.
    DIV8 = an individual section (e.g. 1926.501). Each has:
    - an N attribute like "1926.501"
    - a HEAD child with the section heading
    - P children with the actual regulatory text
    """
    root = ET.fromstring(xml_text)
    for div in root.iter("DIV8"):
        num = div.get("N", "").replace("§", "").strip()
        head = div.find("HEAD")
        heading = element_text(head) if head is not None else""

        #Body text: everything except the HEAD, source citations, etc

        paragraphs = []
        for child in div:
            if child.tag in {"HEAD", "CITA","SOURCE","AUTH"}:
                continue
            text = element_text(child)
            if text:
                paragraphs.append(text)

        body = "\n".join(paragraphs)
        if num and body:
            yield{"section":num, "title": heading, "text": body}

# Output


def main():
    print(f"Fetching Title {TITLE} Part {PART} from eCFR...")
    xml_text = fetch_part_xml()
    print(f"Got {len(xml_text) / 1_000_000:.1f} MB of XML, parsing...")

    count = 0
    with open("sections.jsonl", "w", encoding="utf-8") as f:
        for record in parse_sections(xml_text):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(f"Wrote {count} sections to sections.jsonl")
    
if __name__ == "__main__":
    main()


