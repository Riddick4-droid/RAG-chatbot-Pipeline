##helper functions for the project

#making imports
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader,DirectoryLoader #loading
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter #chunking
from langchain_openai import OpenAIEmbeddings #embedding
from langchain_core.documents import Document #document schema
from typing import List,Dict,Optional,Literal,Union
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import Pinecone
from langchain_openai import ChatOpenAI #chat model
from langchain_core.prompts import ChatPromptTemplate #prompt template
import pinecone
import weaviate
import boto3
import logging
import os
import torch

#setting up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

#loading documents function
def load_documents_from_directory(directory_path: str) -> List[Document]:
    """
    Load documents from a specified directory using DirectoryLoader.
    
    Args:
        directory_path (str): The path to the directory containing the documents.
    Returns:
        list: A list of loaded documents.
    """
    try:
        loader = DirectoryLoader(directory_path, 
                                 glob=["**/*.pdf","**/*.PDF"],
                                 show_progress=True,
                                 loader_cls=PyPDFLoader) #configurable glob pattern for different file types
        documents = loader.load()
        logging.info(f"Successfully loaded {len(documents)} documents from {directory_path}")
        return documents
    except Exception as e:
        logging.error(f"Error loading documents from {directory_path}: {e}")
        return []


#filtering function
def filter_documents(documents: List[Document]) -> List[Document]:
    #ading logging
    logging.info("Filtering documents...")

    filtered_docs = []
    for doc in documents:
        if doc.page_content.strip():  # checks if page content is not empty
            # extract source page number and file name from metadata
            source = doc.metadata.get('source', '')
            page_number = doc.metadata.get('page', 'unknown')
            file_name = os.path.basename(source)
            author = doc.metadata.get('author','N/A')

            # Create a new Document with the extracted information
            filtered_doc = Document(
                page_content=doc.page_content,
                metadata={
                    'source': source,
                    'page_number': page_number,
                    'file_name': file_name,
                    'author': author
                }
            )
            filtered_docs.append(filtered_doc)
    logging.info(f"Filtered documents: {len(filtered_docs)}")
    return filtered_docs
    
def split_documents(documents: List[Document],
                    chunk_size: int = 1500, #configurable chunk size
                    chunk_overlap: int = 750) -> List[Document]:
    logging.info("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size,
                                                   chunk_overlap=chunk_overlap)
    split_docs = []
    for doc in documents:
        chunks = text_splitter.split_text(doc.page_content)
        for i, chunk in enumerate(chunks):
            split_doc = Document(
                page_content=chunk,
                metadata={
                    'source': doc.metadata.get('source', ''),
                    'page_number': doc.metadata.get('page_number', 'unknown'),
                    'file_name': doc.metadata.get('file_name', ''),
                    'chunk_index': i
                }
            )
            split_docs.append(split_doc)
    logging.info(f"Split documents into chunks: {len(split_docs)}")
    return split_docs


# function to load embedding model
def get_embedding_model(
    provider: Literal["huggingface", "openai"] = "huggingface",
    model_name: str = None
) -> Union[HuggingFaceEmbeddings, OpenAIEmbeddings]:

    # OpenAI embedding model
    if provider.lower() == "openai":

        if model_name is None:
            model_name = "text-embedding-3-small"

        logging.info(f"Loading OpenAI embedding model: {model_name}")

        return OpenAIEmbeddings(
            model=model_name
        )

    # HuggingFace embedding model
    elif provider.lower() == "huggingface":

        if model_name is None:
            model_name = "sentence-transformers/all-MiniLM-L6-v2"

        logging.info(f"Loading HuggingFace embedding model: {model_name}")

        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={
                "device": "cuda" if torch.cuda.is_available() else "cpu"
            }
        )

    else:
        logging.error("Invalid embedding provider.")
        raise ValueError("Invalid embedding provider.")


# function to embed documents
def embed_documents(
    documents: List[Document],
    provider: Literal["huggingface", "openai"] = "huggingface",
    model_name: str = None
) -> List[List[float]]:

    # check if documents exist
    if not documents:
        logging.warning("No documents provided.")
        return []

    # load embedding model dynamically
    embedding_model = get_embedding_model(
        provider=provider,
        model_name=model_name
    )

    # extract text from documents
    texts = [doc.page_content for doc in documents]

    # generate embeddings
    embeddings = embedding_model.embed_documents(texts)

    logging.info(f"Generated embeddings for {len(documents)} documents.")

    return embeddings

