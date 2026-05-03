#takes the pipeline from the utils.py file
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from src.utils import filter_documents, split_documents, get_embedding_model,load_documents_from_directory
import pinecone
import weaviate
import os
import logging
from typing import Literal, List, Optional,Dict,Union

#importing langchain classes for pinecone and weaviate vectorstore integration
from pinecone import ServerlessSpec
from weaviate.classes.init import Auth
from weaviate.classes.config import Configure, Property, DataType

#importing langchain classes for pinecone and weaviate vectorstore integration
from langchain_pinecone import PineconeVectorStore
from langchain_weaviate import WeaviateVectorStore
from langchain_core.documents import Document


load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT")   
WEAVIATE_URL = os.getenv("WEAVIATE_URL")
WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
HUGGING_FACE_TOKEN = os.getenv("HUGGING_FACE_TOKEN")

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
os.environ["HUGGING_FACE_TOKEN"] = HUGGING_FACE_TOKEN
os.environ['WEAVIATE_URL'] = WEAVIATE_URL
os.environ['WEAVIATE_API_KEY'] = WEAVIATE_API_KEY


loaded_data = load_documents_from_directory(directory_path="C:\\Users\\LENOVO\\Desktop\\rag-chatbot\\RAG-chatbot-Pipeline\\data")
filtered_data = filter_documents(loaded_data)
split_data = split_documents(filtered_data)


#embedding_model = get_embedding_model(model_name="all-MiniLM-L6-v2") #configure provider if you want




logging.basicConfig(level=logging.INFO)


class VectorStoreClass:
    def __init__(
        self,
        vector_store: Literal["pinecone", "weaviate"] = "pinecone",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",#for huggingface embedding model
        dimension: int = 384, #dimension for the embedding model
    ):
        self.vector_store = vector_store
        self.embedding_model = get_embedding_model(model_name = model_name)
        self.dimension = dimension

        # will be set later so for now set to None
        self.index = None
        self.client = None
        self.collection = None
        self.vstore = None

    def create_vector_store(
        self,
        documents: List[Document],
        pinecone_index_name: Optional[str] = None,
        weaviate_classname: Optional[str] = None,
        batch_size_upsert: int = 2,
    ):
        logging.info("Creating vector store...")
        self.batch_size_upsert = batch_size_upsert

        try:
            #connecting to pinecone and creating index if it doesn't exist
            if self.vector_store == "pinecone":
                pc = pinecone.Pinecone(
                    api_key=PINECONE_API_KEY,
                    environment=PINECONE_ENVIRONMENT,
                )

                # create index if not exists
                if pinecone_index_name not in [i["name"] for i in pc.list_indexes()]:
                    pc.create_index(
                        name=pinecone_index_name,
                        dimension=self.dimension,
                        spec=ServerlessSpec(
                            cloud="aws",
                            region=PINECONE_ENVIRONMENT,
                        ),
                    )
                else:
                    logging.info(f"Index '{pinecone_index_name}' already exists.")

                #connect to the index
                self.index = pc.Index(pinecone_index_name)

                # setting up the LangChain wrapper for Pinecone
                #this will upsert the documents into the pinecone index and
                # also allow us to use the same wrapper for retrieval later on without having to worry
                # about the underlying implementation details of pinecone
                self.vstore = PineconeVectorStore.from_documents(
                    documents=documents,
                    index_name=pinecone_index_name,
                    embedding=self.embedding_model
                )
                logging.info(f"Pinecone index '{pinecone_index_name}' created and documents upserted.")

            elif self.vector_store == "weaviate":
                #connect to weaviate cloud cluster
                self.client = weaviate.connect_to_weaviate_cloud(
                    cluster_url=WEAVIATE_URL,
                    auth_credentials=Auth.api_key(
                        api_key=WEAVIATE_API_KEY
                    ),
                )

                collection_name = weaviate_classname

                if not self.client.collections.exists(collection_name):
                    #create collection with properties for content, source and embedding
                    self.client.collections.create(
                        name=collection_name,
                        properties=[
                            Property(name="content", data_type=DataType.TEXT),
                            Property(name="source", data_type=DataType.TEXT),
                            Property(name="embedding", data_type=DataType.NUMBER_ARRAY),
                        ],
                    )
                    logging.info(f"Collection '{collection_name}' created.")
                else:
                    logging.info(f"Collection '{collection_name}' exists.")

                self.collection = self.client.collections.get(collection_name)

                # LangChain wrapper for Weaviate
                self.vstore = WeaviateVectorStore.from_documents(
                    documents=documents,
                    client=self.client,
                    index_name=collection_name,
                    text_key="content",
                    embedding=self.embedding_model,
                )
                #close the client connection after upserting documents to free up resources
                self.client.close()

            else:
                raise ValueError("Unsupported vector store")

        except Exception as e:
            logging.error(f"Error: {e}")
            raise e

    # when we call the add_documents method, it will add new documents to the existing
    # index without creating a new index or overwriting existing documents.
    # It will use the same embedding model to convert the new documents into vectors and then upsert them into the vector store in batches for efficiency.
    #now anytime we want to add new documents to the existing index, we can simply call the add_documents method with the new documents and it will handle the embedding and upsert process for us without affecting the existing documents in the index.
    def add_documents(self, documents: List[Document]):
        if not self.vstore:
            raise ValueError("Vector store not initialized")
        logging.info(f"Adding {len(documents)} documents to the vector store...")
        self.vstore.add_documents(documents) #documents is a list of langchain Document objects
        logging.info("Documents added successfully.")

    def get_retriever(
        self,
        k: int = 4,
        search_type: str = "similarity_score_threshold",
        score_threshold: float = 0.5,
        filters: Optional[Dict] = None,
    ):
        """
        Create a LangChain retriever with similarity threshold support.
        """

        if not self.vstore:
            raise ValueError("Vector store not initialized")

        # Search configuration
        search_kwargs = {
            "k": k,
            "score_threshold": score_threshold,
        }

        # Add metadata filters if provided
        if filters:
            search_kwargs["filter"] = filters

    # Logging
        logging.info(
        f"Creating retriever with "
        f"search_type='{search_type}' "
        f"and search_kwargs={search_kwargs}"
        )

        # Return retriever object
        return self.vstore.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs,
    )

    def query(
    self,
    query: str,
    k: int = 4,
    score_threshold: float = 0.5,
    filters: Optional[Dict] = None,
):
        """
    Query vector store using retriever.
    """

        if not self.vstore:
            raise ValueError("Vector store not initialized")

        # Create retriever
        retriever = self.get_retriever(
        k=k,
        search_type="similarity_score_threshold",
        score_threshold=score_threshold,
        filters=filters,
    )
    # Retrieve matching documents
        docs = retriever.invoke(query)
    # Format results
        return [
        {
            "content": doc.page_content,
            "metadata": doc.metadata,
            "Similarity Score": doc.metadata.get("relevance_score", "N/A"), 
        }
        for doc in docs
    ]

#initialize vector store instance and create index with initial documents
logging.info("Initializing vector store instance and creating index with initial documents...")
vector_store_instance = VectorStoreClass(vector_store="weaviate", model_name="all-MiniLM-L6-v2", dimension=384)
logging.info("Creating vector store and upserting initial documents...")

#create vector store and upsert documents into the index
#vector_store_instance.create_vector_store(documents=split_data, weaviate_classname="MedicalDocs", batch_size_upsert=2)

#example query to test the retrieval from the vector store
#retriever = vector_store_instance.get_retriever(k=3, score_threshold=0.5)

#query_result = vector_store_instance.query(query="What are the symptoms of diabetes?", k=3, score_threshold=0.5) 
#logging.info(f"Query results: \n{query_result['content']} \n metadata: {query_result['metadata']} \n similarity score: {query_result['Similarity Score']}")