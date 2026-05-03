#takes new files from the data directory, processes them and adds to the vector store index
import os
import logging
from typing import List, Optional, Literal
from dotenv import load_dotenv

#importing langchain classes for document loading and processing
from langchain_community.document_loaders import PyPDFLoader,DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

#load from utils.py
from src.utils import load_documents_from_directory, filter_documents, split_documents, get_embedding_model

#load from store_index.py
from src.store_index import VectorStoreClass

new_docs_directory = "C:\\Users\\LENOVO\\Desktop\\rag-chatbot\\RAG-chatbot-Pipeline\\new_docs" #directory for new documents to be added

logging.basicConfig(level=logging.INFO)

def add_new_documents_to_vector_store(vector_store_instance: VectorStoreClass, new_docs_directory: str):
    #load new documents
    new_loaded_docs = load_documents_from_directory(new_docs_directory)
    
    if not new_loaded_docs:
        logging.info("No new documents found to add.")
        return
    
    #filter and split new documents
    new_filtered_docs = filter_documents(new_loaded_docs)
    new_split_docs = split_documents(new_filtered_docs)
    
    if not new_split_docs:
        logging.info("No valid documents found after filtering and splitting.")
        return
    
    #add new documents to vector store index with the add_documents method in the VectorStoreClass but 
    #we need to initialize the vector store instance first and then call the add_documents method to add new documents to the existing index
    #so initialize vector store instance such that it connects to the existing index and then call the add_documents method to add new documents to the existing index
    vector_store_instance.add_documents(documents=new_split_docs, weaviate_classname="MedicalDocs", batch_size_upsert=2) 
    
if __name__ == "__main__":
    #initialize vector store instance to connect to existing index
    vector_store_instance = VectorStoreClass(vector_store="weaviate", model_name="all-MiniLM-L6-v2", dimension=384)
    
    #add new documents to vector store index
    add_new_documents_to_vector_store(vector_store_instance, new_docs_directory)