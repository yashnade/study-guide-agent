import streamlit as st
import os
import pandas as pd
from typing import List
import requests 

# Pydantic Imports (FIXED: Using direct Pydantic imports)
from pydantic import BaseModel, Field

# LangChain and RAG Imports
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
# FIXED: Using OllamaLLM from langchain-ollama (assuming you installed it: pip install langchain-ollama)
from langchain_ollama import OllamaLLM 
from langchain_community.embeddings import OllamaEmbeddings 

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import JsonOutputParser
from langchain.schema import Document

# --- CONFIGURATION (CRUCIAL FIX: Using :latest tag) ---
# This tag matches the output you provided: llama3:latest
LLM_MODEL = "llama3:latest" 
EMBEDDING_MODEL = "nomic-embed-text" 
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
OLLAMA_BASE_URL = "http://localhost:11434"

# --- 1. Structured Output Schema (Pydantic for guaranteed JSON format) ---

class Flashcard(BaseModel):
    """A Pydantic model for a single flashcard."""
    front: str = Field(description="The question, term, or prompt for the front of the card.")
    back: str = Field(description="The definition, answer, or explanation for the back of the card.")

class QAPair(BaseModel):
    """A Pydantic model for a single Question and Answer pair."""
    question: str = Field(description="A factual question derived from the context.")
    answer: str = Field(description="The detailed answer to the question.")

class StudyGuide(BaseModel):
    """The complete structured study guide output."""
    key_topic_summary: str = Field(description="A concise, multi-bullet-point summary of the main themes and topics found in the context.")
    qa_pairs: List[QAPair] = Field(description="A list of 5 generated question-answer pairs for self-quizzing.")
    flashcards: List[Flashcard] = Field(description="A list of 5 flashcards for repetition.")

# --- 2. CORE RAG FUNCTIONS (Cached for performance) ---

def check_ollama_status():
    """Checks if the Ollama service is running locally."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags")
        response.raise_for_status()
        return True
    except (requests.exceptions.ConnectionError, requests.exceptions.HTTPError):
        return False

# FIX: Removed @st.cache_resource from initialize_models 
# and moved caching logic to the safe 'get_models' below.
def initialize_models(status_block=None):
    """Initialize Ollama LLM and Embeddings, checking for the running Ollama service."""
    if status_block is None:
        status_block = st.empty()

    status_block.info("Checking Ollama service status...")
    if not check_ollama_status():
        status_block.error(f"Ollama connection failed at {OLLAMA_BASE_URL}. Ensure 'ollama serve' is running.")
        return None, None

    status_block.info(f"Ollama service active. Loading models: {LLM_MODEL}, {EMBEDDING_MODEL}...")

    try:
        # Using OllamaLLM for the LLM
        # FIX: Added format="json" for reliable structured output
        llm = OllamaLLM(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.1, format="json")
        # Using OllamaEmbeddings for the embedding model
        embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
        
        # Test models to ensure they are available
        llm.invoke("Test LLM initialization.") 
        embeddings.embed_query("test embedding initialization")
        
        status_block.success("Ollama models loaded successfully!")
        return llm, embeddings
    except Exception as e:
        # This will now catch the 'nomic-embed-text' not found error
        status_block.error(f"Error loading models (Did you pull them?): {e}")
        return None, None

# NEW: Safe caching function for the expensive model objects
@st.cache_resource
def get_models():
    """Wrapper to safely cache the expensive model initialization."""
    # We pass None here because we rely on the main function to handle the UI status block
    return initialize_models(status_block=st.empty()) 


def get_document_loader(file_path, file_extension):
    """Selects the correct LangChain Document Loader based on file extension."""
    if file_extension == '.pdf':
        return PyPDFLoader(file_path)
    elif file_extension == '.csv':
        # CSV Loader needs the column containing the content, assuming 'Content' from sample
        # NOTE: This assumes a column named 'Content' exists in the CSV
        return CSVLoader(file_path, encoding='utf-8')
    elif file_extension == '.txt':
        return TextLoader(file_path, encoding='utf-8')
    raise ValueError(f"Unsupported file type: {file_extension}")

@st.cache_resource(hash_funcs={type(st.empty): lambda x: None, type(st.status): lambda x: None})
def load_and_index_data(uploaded_file, llm, embeddings):
    """Loads, splits, embeds data, and creates the ChromaDB retriever."""
    if not uploaded_file:
        return None, None # Return None for both retriever and file name
    
    # 1. Save uploaded file to a temporary location
    file_extension = os.path.splitext(uploaded_file.name)[1].lower()
    temp_file_path = f"./temp_file_{uploaded_file.name}"
    
    # Write to disk as LangChain loaders expect a file path
    with open(temp_file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # 2. Load Documents
    loader = get_document_loader(temp_file_path, file_extension)
    documents = loader.load()

    # 3. Split Documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    
    # 4. Create Embeddings and Vector Store
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="study_guide_rag"
    )
    
    # Clean up temp file
    os.remove(temp_file_path)

    # Return retriever and the file name
    return vectorstore.as_retriever(search_kwargs={"k": 4}), uploaded_file.name

def generate_study_guide(retriever, level: str, llm: OllamaLLM) -> StudyGuide:
    """Creates and invokes the RAG chain for structured output."""
    
    parser = JsonOutputParser(pydantic_object=StudyGuide)
    format_instructions = parser.get_format_instructions()
    
    # FIX: Updated prompt to be extremely strict, leveraging the 'format="json"' setting on the LLM
    SYSTEM_PROMPT = """
    You are a world-class educational AI Agent specializing in generating study materials from provided context.
    
    **Instructions:**
    1. **Difficulty:** Generate the content (Summary, Q&A, Flashcards) at a **{level}** difficulty level. Adjust vocabulary and depth accordingly.
    2. **Factual Basis:** You MUST use ONLY the information contained within the 'CONTEXT'. Do not use external knowledge.
    3. **Output Format:** You MUST return ONLY the single, valid JSON object that strictly conforms to the following schema. 
       DO NOT include any explanatory text, preamble, postamble, or descriptive sentences outside the JSON object itself.
       Schema: {format_instructions}
    """

    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT),
         ("human", "CONTEXT: {context}")]
    )
    
    # Generate a context query that encourages broad retrieval across the document
    def get_context_query(level):
        return f"Generate study materials for the entire document at {level} level."

    def format_docs(docs):
        """Formats the retrieved documents into a single string for the prompt."""
        return "\n\n---\n\n".join(doc.page_content for doc in docs)
        
    # FIX: Use partial to inject the format_instructions (complex string) before runtime.
    # This leaves {context} and {level} as the remaining variables required at runtime.
    prompt_with_instructions = prompt.partial(format_instructions=format_instructions)

    # 1. Define the retrieval pipeline to get the context string
    retrieval_pipeline = (
        # Start with the input {"level": level}
        RunnableLambda(lambda x: get_context_query(x['level']))
        | retriever
        | RunnableLambda(format_docs) # Output is now a raw context string
    )
    
    # 2. Build the final chain:
    rag_chain = (
        # Assign the output of the retrieval pipeline to the key 'context'.
        # Input: {"level": level} -> Output: {"level": level, "context": context_string}
        RunnablePassthrough.assign(context=retrieval_pipeline)
        | prompt_with_instructions # Now receives the dictionary containing {'level', 'context'}
        | llm.bind(stop=["\n\n"]) 
        | parser
    )
    # FIX END

    # The invoke call is correct as it passes {"level": level} initially.
    # We rely on the LLM's internal JSON mode and the explicit prompt instruction for clean output.
    guide_dict = rag_chain.invoke({"level": level})
    return StudyGuide.parse_obj(guide_dict)

# --- 3. STREAMLIT UI LAYOUT ---

def main():
    st.set_page_config(
        page_title="Free Local AI Study Agent (Ollama RAG)",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    st.title("📚 Open-Source Study Guide Agent (Ollama + LangChain)")
    st.markdown("""
        Use this local, free tool to instantly generate personalized study materials (Summaries, Q&A, Flashcards) 
        from your educational content (PDFs, notes, CSVs). Runs entirely on your CPU using Ollama.
    """)
    
    # FIX: We now call the wrapper function get_models() which safely uses cache.
    # We display the initialization status in the main body.
    with st.container():
        model_status_placeholder = st.empty()
        llm, embeddings = get_models()
        # Pass the placeholder to initialize_models via the cached call
        initialize_models(model_status_placeholder) 
        
    if not llm:
        st.stop()

    # --- Sidebar for Control ---
    st.sidebar.header("1. Upload Course Material")
    uploaded_file = st.sidebar.file_uploader(
        "Upload File (PDF, TXT, or CSV)", type=["pdf", "txt", "csv"], key="uploader"
    )

    st.sidebar.header("2. Personalization")
    difficulty_level = st.sidebar.selectbox(
        "Select Difficulty Level",
        options=["Beginner", "Intermediate", "Advanced"],
        index=1,
        key="difficulty"
    )
    
    # --- Main Generation Logic ---
    if st.sidebar.button("Process & Generate Study Guide", type="primary", disabled=uploaded_file is None):
        # Clear previous state on new button click
        st.session_state.retriever = None
        st.session_state.study_guide = None
        st.session_state.current_file_name = None

        with st.status("Processing and Indexing Data...", expanded=True) as status:
            # Load and index data
            retriever, file_name = load_and_index_data(llm=llm, embeddings=embeddings, uploaded_file=uploaded_file)
            st.session_state.retriever = retriever
            st.session_state.current_file_name = file_name
            
            if retriever:
                # FIX: Removed icon argument
                status.update(label="Data Indexed Successfully! Generating Content...", state="running")
                
                # Generate Content
                try:
                    study_guide = generate_study_guide(retriever, difficulty_level, llm)
                    st.session_state.study_guide = study_guide
                    # FIX: Removed icon argument
                    status.update(label="Study Guide Complete!", state="complete")
                except Exception as e:
                    # FIX: Removed icon argument
                    status.update(label="Generation Failed", state="error")
                    st.error(f"Generation Error (LLM may have failed structured output): {e}")
            else:
                # FIX: Removed icon argument
                status.update(label="Indexing Failed.", state="error")

    # --- Display Results ---
    if 'study_guide' in st.session_state and st.session_state.study_guide and st.session_state.current_file_name:
        guide = st.session_state.study_guide
        file_title = os.path.basename(st.session_state.current_file_name)
        st.subheader(f"📖 Study Guide for: **{file_title}**")
        
        # 1. Summary
        st.markdown("### 1. Key Topic Summary")
        st.info(guide.key_topic_summary)

        # 2. Q&A
        st.markdown("### 2. Auto-Generated Q&A")
        qa_df = pd.DataFrame([qa.dict() for qa in guide.qa_pairs])
        st.dataframe(
            qa_df, 
            column_order=("question", "answer"),
            hide_index=True,
            use_container_width=True
        )

        # 3. Flashcards
        st.markdown("### 3. Flashcards for Repetition")
        
        num_cards = len(guide.flashcards)
        cols = st.columns(min(num_cards, 4)) # Max 4 columns
        
        for i, card in enumerate(guide.flashcards):
            with cols[i % min(num_cards, 4)]:
                with st.expander(f"**Card {i+1}** : {card.front}", expanded=False):
                    st.markdown(f"**Answer:** {card.back}")

if __name__ == "__main__":
    # Initialize session state keys
    if 'retriever' not in st.session_state:
        st.session_state.retriever = None
    if 'study_guide' not in st.session_state:
        st.session_state.study_guide = None
    if 'current_file_name' not in st.session_state:
        st.session_state.current_file_name = None

    main()
