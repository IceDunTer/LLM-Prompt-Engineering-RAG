import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

texts = [
    "Привет, Мир!",
    "Привет, ПММ!"
]

embeddings = model.encode(texts, convert_to_tensor=True)

print("\nЭмбеддинг первого текста:")
print(embeddings[0].cpu().numpy())

print("\nЭмбеддинг второго текста:")
print(embeddings[1].cpu().numpy())

scores = F.cosine_similarity(embeddings.unsqueeze(1), embeddings.unsqueeze(0), dim=-1)
print(f"\nКосинусное сходство:\n{scores.cpu().numpy()}")
