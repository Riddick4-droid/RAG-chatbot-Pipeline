import argparse
from dataclasses import dataclass


@dataclass
class Config:
    vectordb: str
    temperature: float
    doc_path: str
    namespace: str
    pinecone_api_key: str
    pinecone_environment: str
    weaviate_url: str
    weaviate_api_key: str


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="RAG chatbot configuration")
    parser.add_argument(
        "--vectordb",
        choices=["weaviate", "pinecone"],
        default="pinecone",
        help="Select the vector database implementation to use.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Temperature for the LLM response generation.",
    )
    parser.add_argument(
        "--doc-path",
        required=True,
        help="Path to the document or directory to ingest.",
    )
    parser.add_argument(
        "--namespace",
        default="default",
        help="Namespace or index name for the vector database.",
    )
    parser.add_argument(
        "--pinecone-api-key",
        default="",
        help="Pinecone API key (only required when using Pinecone).",
    )
    parser.add_argument(
        "--pinecone-environment",
        default="",
        help="Pinecone environment name (only required when using Pinecone).",
    )
    parser.add_argument(
        "--weaviate-url",
        default="http://localhost:8080",
        help="Weaviate instance URL (only required when using Weaviate).",
    )
    parser.add_argument(
        "--weaviate-api-key",
        default="",
        help="Weaviate API key if authentication is enabled.",
    )

    args = parser.parse_args()

    return Config(
        vectordb=args.vectordb,
        temperature=args.temperature,
        doc_path=args.doc_path,
        namespace=args.namespace,
        pinecone_api_key=args.pinecone_api_key,
        pinecone_environment=args.pinecone_environment,
        weaviate_url=args.weaviate_url,
        weaviate_api_key=args.weaviate_api_key,
    )


if __name__ == "__main__":
    config = parse_args()
    print(config)
