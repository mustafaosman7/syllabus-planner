import sys
import pdfplumber


def pdf_to_text(path):
    """Return a list of (page_number, text) for every page in the PDF. (for citing purposes)"""
    pages = []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            pages.append((number, text))
    return pages


if __name__ == "__main__":
    for number, text in pdf_to_text(sys.argv[1]):
        print(f"--- page {number} ---")
        print(text)