import streamlit as st
import os
import pandas as pd
from typing import List
import requests 

# Pydantic Imports
from pydantic import BaseModel, Field

# LangChain and RAG Imports
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM 
from langchain_community.embeddings import OllamaEmbeddings 

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import JsonOutputParser
from langchain.schema import Document

# --- CONFIGURATION ---
LLM_MODEL = "llama3:latest" 
EMBEDDING_MODEL = "nomic-embed-text" 
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
OLLAMA_BASE_URL = "http://localhost:11434"

# --- 1. Structured Output Schema (Pydantic) ---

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

# --- 2. CORE RAG FUNCTIONS (Backend Logic) ---

def check_ollama_status():
    """Checks if the Ollama service is running locally."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags")
        response.raise_for_status()
        return True
    except (requests.exceptions.ConnectionError, requests.exceptions.HTTPError):
        return False

@st.cache_resource
def get_models():
    """
    Safely initializes and caches the LLM and Embeddings objects.
    This function handles all model initialization and status checks.
    """
    # Use a permanent placeholder for initialization status
    status_block = st.empty()
    
    # 1. Check Ollama Service
    status_block.info("Checking Ollama service status...")
    if not check_ollama_status():
        status_block.error(f"Ollama connection failed at {OLLAMA_BASE_URL}. Ensure 'ollama serve' is running.")
        return None, None, None

    status_block.info(f"Ollama service active. Loading models: {LLM_MODEL}, {EMBEDDING_MODEL}...")

    try:
        # 2. Initialize Models (llm for structured output, llm_chat for conversational)
        llm = OllamaLLM(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.1, format="json")
        # FIX: Changed "None" to "" for unstructured output
        llm_chat = OllamaLLM(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.5, format="") 
        embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
        
        # 3. Test Models to ensure they are available
        llm.invoke("Test LLM initialization.") 
        embeddings.embed_query("test embedding initialization")
        
        status_block.success("Ollama models loaded successfully!")
        return llm, llm_chat, embeddings # Return both LLM instances
    except Exception as e:
        status_block.error(f"Error loading models (Did you pull them?): {e}")
        return None, None, None

def get_document_loader(file_path, file_extension):
    """Selects the correct LangChain Document Loader based on file extension."""
    if file_extension == '.pdf':
        return PyPDFLoader(file_path)
    elif file_extension == '.csv':
        # NOTE: Assumes a column named 'Content' exists in the CSV
        return CSVLoader(file_path, encoding='utf-8')
    elif file_extension == '.txt':
        return TextLoader(file_path, encoding='utf-8')
    raise ValueError(f"Unsupported file type: {file_extension}")

# Added lambda hash_funcs to prevent Streamlit from trying to hash model objects 
# or status placeholders if they were mistakenly passed.
@st.cache_resource(hash_funcs={type(OllamaLLM): lambda x: 0, type(OllamaEmbeddings): lambda x: 0})
def load_and_index_data(uploaded_file, llm_json, embeddings, llm_chat):
    """Loads, splits, embeds data, and creates the ChromaDB retriever."""
    if not uploaded_file:
        return None, None
    
    # 1. Save uploaded file to a temporary location
    file_extension = os.path.splitext(uploaded_file.name)[1].lower()
    temp_file_path = f"./temp_file_{uploaded_file.name}"
    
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
        collection_name="study_guide_rag",
        persist_directory="./chroma_db"
    )
    
    # Clean up temp file
    os.remove(temp_file_path)

    return vectorstore.as_retriever(search_kwargs={"k": 4}), uploaded_file.name

def generate_study_guide(retriever, level: str, llm: OllamaLLM) -> StudyGuide:
    """Creates and invokes the RAG chain for structured output."""
    
    parser = JsonOutputParser(pydantic_object=StudyGuide)
    format_instructions = parser.get_format_instructions()
    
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
        
    prompt_with_instructions = prompt.partial(format_instructions=format_instructions)

    # 1. Define the retrieval pipeline to get the context string
    retrieval_pipeline = (
        RunnableLambda(lambda x: get_context_query(x['level']))
        | retriever
        | RunnableLambda(format_docs) 
    )
    
    # 2. Build the final chain:
    rag_chain = (
        RunnablePassthrough.assign(context=retrieval_pipeline)
        | prompt_with_instructions 
        | llm.bind(stop=["\n\n"]) 
        | parser
    )

    guide_dict = rag_chain.invoke({"level": level})
    return StudyGuide.parse_obj(guide_dict)

def run_conversational_qa(user_input: str, retriever, llm_chat: OllamaLLM):
    """
    Creates and runs a simple RAG chain for conversational Q&A.
    Uses the llm_chat instance (no forced JSON) for better conversational flow.
    """

    def format_docs(docs):
        """Formats retrieved documents for chat context."""
        return "\n\n".join(doc.page_content for doc in docs)

    # Simplified system prompt for chat
    chat_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a helpful study assistant. Use the following context to answer the user's question concisely. If the information is not in the context, state that you do not know. CONTEXT: {context}"),
            ("human", "{question}")
        ]
    )

    rag_chain = (
        {"context": retriever | RunnableLambda(format_docs), "question": RunnablePassthrough()}
        | chat_prompt
        | llm_chat 
    )
    
    # Invoke the chain with the raw user input
    response = rag_chain.invoke(user_input)
    
    # FIX: Ensure we extract the content property if the response is an LLMResult object
    if isinstance(response, str):
        return response
    elif hasattr(response, 'content'):
        return response.content
    else:
        # Fallback to string conversion if the structure is unexpected
        return str(response) 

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
    
    # --- MODEL INITIALIZATION ---
    # get_models now returns llm_json, llm_chat, and embeddings
    result = get_models()
    if result is None or result[0] is None:
        st.error("Model initialization failed. Cannot run application.")
        st.stop()
        
    llm_json, llm_chat, embeddings = result
    
    # --- SIDEBAR & SETUP ---
    st.sidebar.header("1. Upload Course Material")
    uploaded_file = st.sidebar.file_uploader(
        "Upload File (PDF, TXT, or CSV)", type=["pdf", "txt", "csv"], key="uploader"
    )

    # --- MAIN UI TABS (Removed Generation History Tab) ---
    tab1, tab2 = st.tabs(["**Study Guide Generator**", "**Conversational Q&A**"])

    # ----------------------------------------------------------------------
    # TAB 1: STRUCTURED GENERATION LOGIC 
    # ----------------------------------------------------------------------
    with tab1:
        st.sidebar.header("2. Personalization")
        difficulty_level = st.sidebar.selectbox(
            "Select Difficulty Level",
            options=["Beginner", "Intermediate", "Advanced"],
            index=1,
            key="difficulty"
        )
        
        if st.sidebar.button("Process & Generate Study Guide", type="primary", disabled=uploaded_file is None):
            # Clear previous generation history for new guide and chat
            st.session_state.retriever = None
            st.session_state.study_guide = None
            st.session_state.current_file_name = None
            st.session_state.messages = [] # Clear chat history when new file is processed

            with st.status("Processing and Indexing Data...", expanded=True) as status:
                # 1. Load and index data
                # FIX: Updated signature to pass arguments explicitly for caching purposes
                retriever, file_name = load_and_index_data(
                    uploaded_file=uploaded_file, 
                    llm_json=llm_json, 
                    embeddings=embeddings, 
                    llm_chat=llm_chat # This argument is needed for hashing
                ) 
                st.session_state.retriever = retriever
                st.session_state.current_file_name = file_name
                
                if retriever:
                    status.update(label="Data Indexed Successfully! Generating Content...", state="running")
                    
                    # 2. Generate Content
                    try:
                        study_guide = generate_study_guide(retriever, difficulty_level, llm_json)
                        st.session_state.study_guide = study_guide
                        status.update(label="Study Guide Complete!", state="complete")
                    except Exception as e:
                        status.update(label="Generation Failed", state="error")
                        st.error(f"Generation Error (LLM may have failed structured output): {e}")
                else:
                    status.update(label="Indexing Failed.", state="error")
        
        # --- Display Results (Moved here) ---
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

    # ----------------------------------------------------------------------
    # TAB 2: CONVERSATIONAL Q&A LOGIC (New Feature)
    # ----------------------------------------------------------------------
    with tab2:
        st.header("Chat with your Study Material")
        
        # Check if data has been indexed
        if st.session_state.retriever is None:
            st.warning("Please upload and process a file in the 'Study Guide Generator' tab first to enable conversational Q&A.")
        else:
            st.info(f"Chatting with: **{st.session_state.current_file_name}**")
            
            # Display chat messages from history
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            # Accept user input
            if prompt := st.chat_input("Ask a question about your study material..."):
                # Add user message to history
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                # Generate and display AI response
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        # Run the conversational RAG chain
                        response = run_conversational_qa(prompt, st.session_state.retriever, llm_chat)
                        st.markdown(response)
                
                # Add AI response to history
                st.session_state.messages.append({"role": "assistant", "content": response})
    
# --- END UI LAYOUT ---

if __name__ == "__main__":
    # Initialize session state keys
    if 'retriever' not in st.session_state:
        st.session_state.retriever = None
    if 'study_guide' not in st.session_state:
        st.session_state.study_guide = None
    if 'current_file_name' not in st.session_state:
        st.session_state.current_file_name = None
    if 'messages' not in st.session_state: 
        st.session_state.messages = []

    main()
