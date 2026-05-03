from huggingface_hub import login
import ipywidgets as widgets
from IPython.display import display
import os 
import logging
from dotenv import load_dotenv
import logging
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace

load_dotenv()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s'   )
#huggingface login
def huggingface_login():
    #add logging to indicate login process
    logging.info("Logging in to HuggingFace Hub...")
    hf_token = os.getenv("HUGGING_FACE_TOKEN")
    if hf_token:
        login(token=hf_token)
        logging.info("Successfully logged in to HuggingFace Hub.")
    else:
        logging.warning("HuggingFace API key not found in environment variables. Please set 'HUGGING_FACE_TOKEN' to use HuggingFace models.")
huggingface_login()

#load model 
def load_model():
    #add logging to indicate model loading
    logging.info("Loading HuggingFace model...")
    model = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V4-Pro",
    task="conversational",
    max_new_tokens=1000,
    do_sample=False,
    repetition_penalty=1.03,
    temperature=0.7,
)
    chat = ChatHuggingFace(llm=model,verbose=True)
    logging.info("Model loaded successfully.")
    return chat

#main
if __name__ == "__main__":
    chat_model = load_model()