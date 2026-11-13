
import streamlit as st

st.set_page_config(
    page_title="Pune Tourist Explorer",
    page_icon="🗺️",
    layout="wide"
)

st.title("🗺️ Pune Tourist Explorer")

st.write(
    "Your intelligent travel companion for exploring Pune."
)

st.info(
    "The Agentic RAG system is under development. "
    "More features are coming soon!"
)

destination = st.text_input(
    "Which place in Pune would you like to explore?"
)

if st.button("Explore"):
    if destination.strip():
        st.success(f"Your exploration of {destination} starts here!")
    else:
        st.warning("Please enter a destination first.")
st.write("Your application is running successfully!")

st.caption("Powered by Python and Streamlit")
st.write("Application running!")