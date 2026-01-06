import os
import shutil
import logging
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from app.core.config import settings

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def ingest_data():
    if not os.path.exists(settings.DATA_PATH):
        os.makedirs(settings.DATA_PATH)
        logger.warning(f"Data directory not found. Created empty directory at: {settings.DATA_PATH}")
        logger.warning("Please upload PDF files to this directory and run the script again.")
        return

    logger.info(f"Loading PDF documents from: {settings.DATA_PATH} ...")
    loader = DirectoryLoader(settings.DATA_PATH, glob="*.pdf", loader_cls=PyPDFLoader)
    try:
        documents = loader.load()
    except Exception as e:
        logger.error(f"Error loading documents: {e}")
        return
    
    if not documents:
        logger.warning("No PDF files found in the data directory!")
        return

    logger.info(f"Successfully loaded {len(documents)} pages.")

    logger.info("Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    logger.info(f"Created {len(chunks)} text chunks.")

    logger.info(f"Initializing Embedding Model ({settings.EMBEDDING_MODEL})...")
    embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)

    if os.path.exists(settings.DB_PATH):
        logger.info("Removing old vector database...")
        shutil.rmtree(settings.DB_PATH)

    logger.info(f"Creating new Vector Database at {settings.DB_PATH}...")
    try:
        Chroma.from_documents(
            documents=chunks, 
            embedding=embeddings, 
            persist_directory=settings.DB_PATH
        )
        logger.info("Knowledge Base built successfully! Vector DB is ready.")
    except Exception as e:
        logger.error(f"Failed to create Vector DB: {e}")

if __name__ == "__main__":
    ingest_data()