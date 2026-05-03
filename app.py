from flask import Flask, request, jsonify
from flask.templating import render_template
from src.store_index import vector_store_instance
from src.utils import load_documents_from_directory, filter_documents, split_documents, get_embedding_model
from src.prompt import system_prompt
from src.model import load_model
import logging
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from dotenv import load_dotenv

load_dotenv()


app = Flask(__name__)

#loading model
embedding_model = get_embedding_model(model_name="sentence-transformers/all-MiniLM-L6-v2") #configure provider if you want


#load from directory and preprocess documents
documents = load_documents_from_directory(directory_path="C:\\Users\\LENOVO\\Desktop\\rag-chatbot\\RAG-chatbot-Pipeline\\data")
filtered_docs = filter_documents(documents)
split_docs = split_documents(filtered_docs)

#creatuing vector store and upserting documents to the index
vector_store_instance.create_vector_store(documents=split_docs, 
                                          weaviate_classname="MedicalDocsBook", 
                                          batch_size_upsert=2)

retriever = vector_store_instance.get_retriever(k=3, 
                                                search_type="similarity_score_threshold", 
                                                score_threshold=0.7,
                                                filters=None)

chat_prompt_template = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])

#load the language model for generating answers
model = load_model()

# first chain to combine retrieved documents and the user query using
# the prompt template and the language model to generate an answer 
# based on the retrieved documents and the user query
first_chain = create_stuff_documents_chain(
    model,
    chat_prompt_template,
)

#create retrieval qa chainwith the retriever and the combine docs chain
retrieval_qa_chain = create_retrieval_chain(
    retriever=retriever,
    combine_docs_chain=first_chain
)

#configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

@app.route('/')
def home():
    return render_template('chat.html')


@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    user_message = data.get('message', '')
    if not user_message:
        return jsonify({'error': 'No message provided'}), 400
    try:
        response = retrieval_qa_chain.invoke({"input": user_message})
        answer = response['answer']
        return jsonify({'response': answer})
    except Exception as e:
        logging.error(f"Error processing chat: {e}")
        return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True,use_reloader=False)