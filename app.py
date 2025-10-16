import streamlit as st
import os
import pandas as pd
from typing import List
import requests 


from pydantic import BaseModel, Field


from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM 
from langchain_community.embeddings import OllamaEmbeddings 

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import JsonOutputParser
from langchain.schema import Document


LLM_MODEL = "llama3:latest" 
EMBEDDING_MODEL = "nomic-embed-text" 
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
OLLAMA_BASE_URL = "http://localhost:11434"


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
   
    status_block = st.empty()
    
   
    status_block.info("Checking Ollama service status...")
    if not check_ollama_status():
        status_block.error(f"Ollama connection failed at {OLLAMA_BASE_URL}. Ensure 'ollama serve' is running.")
        return None, None, None

    status_block.info(f"Ollama service active. Loading models: {LLM_MODEL}, {EMBEDDING_MODEL}...")

    try:
        
        llm = OllamaLLM(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.1, format="json")
        
        llm_chat = OllamaLLM(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.5, format="") 
        embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
        
        
        llm.invoke("Test LLM initialization.") 
        embeddings.embed_query("test embedding initialization")
        
        status_block.success("Ollama models loaded successfully!")
        return llm, llm_chat, embeddings 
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


@st.cache_resource(hash_funcs={type(OllamaLLM): lambda x: 0, type(OllamaEmbeddings): lambda x: 0})
def load_and_index_data(uploaded_file, llm_json, embeddings, llm_chat):
    """Loads, splits, embeds data, and creates the ChromaDB retriever."""
    if not uploaded_file:
        return None, None
    

    file_extension = os.path.splitext(uploaded_file.name)[1].lower()
    temp_file_path = f"./temp_file_{uploaded_file.name}"
    
    with open(temp_file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    
    loader = get_document_loader(temp_file_path, file_extension)
    documents = loader.load()

    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="study_guide_rag",
        persist_directory="./chroma_db"
    )
    
    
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
    
    
    def get_context_query(level):
        return f"Generate study materials for the entire document at {level} level."

    def format_docs(docs):
        """Formats the retrieved documents into a single string for the prompt."""
        return "\n\n---\n\n".join(doc.page_content for doc in docs)
        
    prompt_with_instructions = prompt.partial(format_instructions=format_instructions)

    
    retrieval_pipeline = (
        RunnableLambda(lambda x: get_context_query(x['level']))
        | retriever
        | RunnableLambda(format_docs) 
    )
    
    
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
    
    
    response = rag_chain.invoke(user_input)
    
    
    if isinstance(response, str):
        return response
    elif hasattr(response, 'content'):
        return response.content
    else:
        
        return str(response) 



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
    
    
    result = get_models()
    if result is None or result[0] is None:
        st.error("Model initialization failed. Cannot run application.")
        st.stop()
        
    llm_json, llm_chat, embeddings = result
    
    
    st.sidebar.header("1. Upload Course Material")
    uploaded_file = st.sidebar.file_uploader(
        "Upload File (PDF, TXT, or CSV)", type=["pdf", "txt", "csv"], key="uploader"
    )

    
    tab1, tab2 = st.tabs(["**Study Guide Generator**", "**Conversational Q&A**"])

    
    
    with tab1:
        st.sidebar.header("2. Personalization")
        difficulty_level = st.sidebar.selectbox(
            "Select Difficulty Level",
            options=["Beginner", "Intermediate", "Advanced"],
            index=1,
            key="difficulty"
        )
        
        if st.sidebar.button("Process & Generate Study Guide", type="primary", disabled=uploaded_file is None):
            
            st.session_state.retriever = None
            st.session_state.study_guide = None
            st.session_state.current_file_name = None
            st.session_state.messages = [] 

            with st.status("Processing and Indexing Data...", expanded=True) as status:
                
                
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
                    
                    
                    try:
                        study_guide = generate_study_guide(retriever, difficulty_level, llm_json)
                        st.session_state.study_guide = study_guide
                        status.update(label="Study Guide Complete!", state="complete")
                    except Exception as e:
                        status.update(label="Generation Failed", state="error")
                        st.error(f"Generation Error (LLM may have failed structured output): {e}")
                else:
                    status.update(label="Indexing Failed.", state="error")
        
        
        if 'study_guide' in st.session_state and st.session_state.study_guide and st.session_state.current_file_name:
            guide = st.session_state.study_guide
            file_title = os.path.basename(st.session_state.current_file_name)
            st.subheader(f"📖 Study Guide for: **{file_title}**")
            
            
            st.markdown("### 1. Key Topic Summary")
            st.info(guide.key_topic_summary)

        
            st.markdown("### 2. Auto-Generated Q&A")
            qa_df = pd.DataFrame([qa.dict() for qa in guide.qa_pairs])
            st.dataframe(
                qa_df, 
                column_order=("question", "answer"),
                hide_index=True,
                use_container_width=True
            )

            
            st.markdown("### 3. Flashcards for Repetition")
            
            num_cards = len(guide.flashcards)
            cols = st.columns(min(num_cards, 4)) # Max 4 columns
            
            for i, card in enumerate(guide.flashcards):
                with cols[i % min(num_cards, 4)]:
                    with st.expander(f"**Card {i+1}** : {card.front}", expanded=False):
                        st.markdown(f"**Answer:** {card.back}")

    
    
    
    with tab2:
        st.header("Chat with your Study Material")
        

        if st.session_state.retriever is None:
            st.warning("Please upload and process a file in the 'Study Guide Generator' tab first to enable conversational Q&A.")
        else:
            st.info(f"Chatting with: **{st.session_state.current_file_name}**")
            
            
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            
            if prompt := st.chat_input("Ask a question about your study material..."):
                
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        
                        response = run_conversational_qa(prompt, st.session_state.retriever, llm_chat)
                        st.markdown(response)
                
                
                st.session_state.messages.append({"role": "assistant", "content": response})
    


if __name__ == "__main__":
    
    if 'retriever' not in st.session_state:
        st.session_state.retriever = None
    if 'study_guide' not in st.session_state:
        st.session_state.study_guide = None
    if 'current_file_name' not in st.session_state:
        st.session_state.current_file_name = None
    if 'messages' not in st.session_state: 
        st.session_state.messages = []

    main()