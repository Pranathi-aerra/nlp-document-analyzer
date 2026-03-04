import PyPDF2
import docx

def extract_text(file, file_type):
    """
    Extract text from txt, pdf, or docx files
    """
    text = ""

    if file_type == "txt":
        text = file.read().decode("utf-8")

    elif file_type == "pdf":
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text += page.extract_text()

    elif file_type == "docx":
        doc = docx.Document(file)
        for para in doc.paragraphs:
            text += para.text + "\n"

    return text