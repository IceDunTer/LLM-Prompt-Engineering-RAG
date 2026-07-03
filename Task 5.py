import torch.nn.functional as F
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

modelName = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(modelName)

def create_faiss_index(chunks, model):
    embeddings = model.encode(chunks, convert_to_tensor=True, normalize_embeddings=True)
    
    vectorstore = FAISS.from_texts(
        texts=chunks,
        embedding=HuggingFaceEmbeddings(
            model_name=modelName, 
            encode_kwargs={'normalize_embeddings': True}
        )
    )
    
    return vectorstore, embeddings

def search_similar_texts(vectorstore, query, top_k=3, min_score=0.5):
    results = vectorstore.similarity_search_with_relevance_scores(query, k=top_k)
    
    filtered_results = [(doc, score) for doc, score in results if score >= min_score]
    
    return filtered_results

def print_search_results(results, query):
    print(f"\n{'='*60}")
    print(f"Поисковый запрос: '{query}'")
    print(f"{'='*60}")
    
    if not results:
        print("\nВ базе знаний не найдено релевантной информации по этому запросу.")
        print(f"{'-'*60}")
        return
    
    for i, (doc, score) in enumerate(results, 1):
        print(f"\nРезультат {i} (сходство: {score:.4f}):")
        text = doc.page_content.strip()
        print(f"Текст: {text}")
        print(f"{'-'*60}")



file_path = "text.txt"
with open(file_path, "r", encoding="utf-8") as file:
    text = file.read()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=70,
    length_function=len,
    separators=["\n\n", "\n", ".", " ", ""]
)

chunks = text_splitter.split_text(text)
print(f"Текст разбит на {len(chunks)} чанков.\n")

print("Создание FAISS векторного хранилища...")
vectorstore, embeddings = create_faiss_index(chunks, model)
print(f"FAISS индекс создан. Размерность эмбеддингов: {embeddings.shape}\n")

queries = [
    "Когда началась современная революция в нейронных сетях?",
    "Что такое механизм самовнимания в трансформерах?",
    "Какие методы используются для борьбы с переобучением?"
]

for query in queries:
    results = search_similar_texts(vectorstore, query, top_k=2, min_score=0.5)
    print_search_results(results, query)
