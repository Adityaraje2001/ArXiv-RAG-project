from utils import pdf_to_text

txt_path, content = pdf_to_text("data/pdfs/test.pdf")

print("Text file created at:", txt_path)
print("Preview:", content[:300])
