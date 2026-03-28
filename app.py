import streamlit as st
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer, util
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

st.title("📊 CA Smart Analyzer")
st.write("Upload PDFs (RTP, MTP, Past Papers) to find repeated concepts")

uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

def extract_text(file):
    doc = fitz.open(stream=file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def split_questions(text):
    lines = text.split("\n")
    questions = []
    for line in lines:
        if len(line) > 50:  # basic filter
            questions.append(line)
    return questions

if uploaded_files:
    all_questions = []

    for file in uploaded_files:
        text = extract_text(file)
        qs = split_questions(text)
        all_questions.extend(qs)

    st.write(f"Total extracted questions: {len(all_questions)}")

    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(all_questions)

    repeated = []
    rare = []

    for i in range(len(all_questions)):
        similarity_scores = util.cos_sim(embeddings[i], embeddings)[0]
        similar_count = sum(score > 0.7 for score in similarity_scores)

        if similar_count > 2:
            repeated.append(all_questions[i])
        else:
            rare.append(all_questions[i])

    st.write(f"Repeated Concepts: {len(repeated)}")
    st.write(f"Rare Questions: {len(rare)}")

    if st.button("Generate PDF"):
        doc = SimpleDocTemplate("output.pdf")
        styles = getSampleStyleSheet()
        content = []

        content.append(Paragraph("🔁 Repeated Concepts", styles["Heading2"]))
        for q in repeated:
            content.append(Paragraph(q, styles["Normal"]))
            content.append(Spacer(1, 10))

        content.append(Paragraph("❌ Rare Questions", styles["Heading2"]))
        for q in rare:
            content.append(Paragraph(q, styles["Normal"]))
            content.append(Spacer(1, 10))

        doc.build(content)

        with open("output.pdf", "rb") as f:
            st.download_button("Download Result PDF", f, file_name="CA_Analysis.pdf")
