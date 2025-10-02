import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings


# Carrega variáveis do arquivo .env
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# Caminho base dos documentos
DATA_PATH = "data/"
DB_FAISS_PATH = "vectorstore/db_faiss"

def load_documents(data_path: str):
    """Carrega todos os documentos (PDF e TXT) do diretório especificado."""
    docs = []
    for root, _, files in os.walk(data_path):
        for file in files:
            filepath = os.path.join(root, file)
            if file.endswith(".pdf"):
                loader = PyPDFLoader(filepath)
                docs.extend(loader.load())
            elif file.endswith(".txt"):
                loader = TextLoader(filepath, encoding="utf-8")
                docs.extend(loader.load())
    return docs


def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    """Divide os documentos em pedaços menores para caberem no contexto do modelo."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return text_splitter.split_documents(documents)


def create_vectorstore(chunks, db_path=DB_FAISS_PATH):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(db_path)
    print(f"Vectorstore salvo em: {db_path}")


def main():
    print("📥 Carregando documentos...")
    documents = load_documents(DATA_PATH)
    print(f"Total de documentos carregados: {len(documents)}")

    print("✂️ Dividindo documentos em chunks...")
    chunks = split_documents(documents)
    print(f"Total de chunks gerados: {len(chunks)}")

    print("🧠 Criando vectorstore (FAISS)...")
    create_vectorstore(chunks)


if __name__ == "__main__":
    main()
