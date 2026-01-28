import PyPDF2

def load_file_text(uploaded_file):
    """
    Reads uploaded TXT or PDF file and returns the extracted text as a string.
    Works for Streamlit's uploaded_file object.
    """
    if uploaded_file.name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")

    elif uploaded_file.name.endswith(".pdf"):
        text = ""
        try:
            reader = PyPDF2.PdfReader(uploaded_file)
            for page in reader.pages:
                text += page.extract_text() or ""
        except Exception as e:
            print(f"⚠️ PDF reading error: {e}")
        return text.strip()

    else:
        return ""
