import os
from langchain_community.llms import HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import pipeline

def load_vectorstore(persist_directory: str = "vectorstore\db_faiss"):
    """Carrega a FAISS vectorstore persistida no diretório especificado."""
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.load_local(persist_directory, embeddings, allow_dangerous_deserialization=True)

def load_llm():
    """Carrega o modelo de linguagem local usando HuggingFace + LangChain wrapper."""
    generator = pipeline(
        "text-generation",
        model="distilgpt2",  # você pode trocar por outro modelo local
        max_new_tokens=200,
        temperature=0.7,
        top_p=0.95,
        repetition_penalty=1.15,
    )
    return HuggingFacePipeline(pipeline=generator)

def query_vectorstore(question: str, vectorstore, llm, k: int = 3):
    """Consulta a vectorstore, pega os documentos mais relevantes e gera resposta com o LLM."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.get_relevant_documents(question)

    context = "\n".join([doc.page_content for doc in docs])
    
    # Limita o tamanho do contexto para evitar exceder o limite do modelo
    max_context_length = 750 # Ajuste conforme necessário, deixando espaço para a pergunta
    if len(context) > max_context_length:
        context = context[:max_context_length]

    prompt = f"Contexto:\n{context}\n\nPergunta: {question}\nResposta:"

    response = llm.invoke(prompt)
    return response

def find_relevant_document(query: str, vectorstore, score_threshold: float = 1.3):
    """
    Encontra o documento mais relevante para a consulta e retorna sua fonte se a 
    pontuação de similaridade for boa o suficiente.
    """
    # Busca o documento mais similar e sua pontuação de distância (L2). Menor é melhor.
    docs_with_scores = vectorstore.similarity_search_with_score(query, k=1)

    if not docs_with_scores:
        return "Nenhum documento encontrado no banco de dados."

    best_doc, score = docs_with_scores[0]
    
    # Se a pontuação for menor que o limiar, consideramos o documento relevante.
    if score < score_threshold:
        # A fonte do documento geralmente está nos metadados.
        source = best_doc.metadata.get("source", "Fonte desconhecida")
        return f"O documento mais relevante é: '{source}' (Pontuação: {score:.2f})"
    else:
        return f"Nenhum documento relevante encontrado para a sua busca. (Melhor pontuação: {score:.2f})"


if __name__ == "__main__":
    print("Carregando o banco de dados de vetores...")
    vectorstore = load_vectorstore()
    print("Banco de dados carregado.")

    while True:
        question = input("\nDigite o que você procura (ou 'exit' para sair): ")
        if question.lower() == "exit":
            break

        result = find_relevant_document(question, vectorstore)
        print(result)
