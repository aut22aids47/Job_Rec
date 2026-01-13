import streamlit as st
from nlp_utils import extract_resume,predict

st.title("Job Recommendation System using NB model")
st.write("Upload your resume in pdf / docx format to get the job recommendation")

uploaded_file = st.file_uploader(
    "Upload Resume (pdf/docx)",
    type=["pdf","docx"]
)

if uploaded_file is not None:
    with st.spinner("Reading Resume .... "):
        resume_text = extract_resume(uploaded_file)
    if resume_text.strip() == "":
        st.error("Could not read the file uploaded")
    else:
        st.subheader("Top 5 Job Recommendations")
        
        results = predict(resume_text)
        
        for job , score in results:
            st.write(f"{job} - {score:.2f}")