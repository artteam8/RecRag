import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from FlagEmbedding import BGEM3FlagModel
from sentence_transformers import SentenceTransformer

def split_into_blocks(text, lines_per_block=5, overlap=0):
    lines = text.split('\n')
    blocks = []
    step = lines_per_block - overlap

    for i in range(0, len(lines), step):
        block = '\n'.join(lines[i:i+lines_per_block])
        if block.strip():
            blocks.append(block)

    return blocks

def get_embeddings(blocks, model, chunk_size=30):
    if isinstance(model, BGEM3FlagModel):
        return model.encode(blocks, batch_size=30, return_dense=True, return_sparse=True, return_colbert_vecs=False)
    else:
        prompt = "Produce embeddings for medical texts on Russian. There can be Markdown formatting for schemes and tables. Pay attention to context.\n"
        return model.encode(blocks, batch_size=10, prompt=prompt)


def group_blocks_by_similarity(blocks, embeddings, threshold, similarity_fn):
    """
    Группирует блоки в чанки на основе сходства с текущим средним вектором чанка.
    similarity_fn: функция, принимающая два вектора и возвращающая сходство.
    """
    chunks = []
    current_chunk = [blocks[0]]
    current_embedding = embeddings[0].copy()  # начинаем с первого блока
    count = 1

    for i in range(1, len(blocks)):
        # Сравниваем текущий средний эмбеддинг чанка со следующим блоком
        sim = similarity_fn(current_embedding, embeddings[i])
        if sim >= threshold:
            current_chunk.append(blocks[i])
            # Обновляем среднее арифметическое
            current_embedding = (current_embedding * count + embeddings[i]) / (count + 1)
            count += 1
        else:
            chunks.append('\n'.join(current_chunk))
            current_chunk = [blocks[i]]
            current_embedding = embeddings[i].copy()
            count = 1

    if current_chunk:
        chunks.append('\n'.join(current_chunk))
    return chunks


def group_blocks_by_similarity_weighted(blocks, embeddings, threshold, similarity_fn):
    """
    То же самое, но для dense и sparse эмбеддингов
    """
    chunks = []
    current_chunk = [blocks[0]]
    current_dense = embeddings['dense_vecs'][0].copy()
    current_sparse = embeddings['lexical_weights'][0].copy()
    count = 1
    
    for i in range(1, len(blocks)):
        current_rep = {'dense_vecs': current_dense, 'lexical_weights': current_sparse}
        sim = similarity_fn(current_rep, {"dense_vecs": embeddings["dense_vecs"][i], "lexical_weights": embeddings["lexical_weights"][i]})
        
        if sim >= threshold:
            current_chunk.append(blocks[i])
            # Обновляем среднее dense
            current_dense = (current_dense * count + embeddings['dense_vecs'][i]) / (count + 1)
            # Обновляем среднее sparse
            new_sparse = {}
            all_tokens = set(current_sparse.keys()) | set(embeddings['lexical_weights'][i].keys())
            for token in all_tokens:
                w1 = current_sparse.get(token, 0.0)
                w2 = embeddings['lexical_weights'][i].get(token, 0.0)
                new_sparse[token] = (w1 * count + w2) / (count + 1)
            current_sparse = new_sparse
            count += 1
        else:
            chunks.append('\n'.join(current_chunk))
            current_chunk = [blocks[i]]
            current_dense = embeddings['dense_vecs'][i].copy()
            current_sparse = embeddings['lexical_weights'][i].copy()
            count = 1
    
    if current_chunk:
        chunks.append('\n'.join(current_chunk))
    return chunks


def semantic_chunking_with_bgem3(text, model, lines_per_block=5, overlap=0, threshold=None, adaptive_percentile=90, use_weighted_score=True, weights=[0.7, 0.3]):
    """
    Основная функция семантического разбиения.
    - text: исходный текст (результат OCR)
    - model: загруженная модель BGEM3FlagModel
    - lines_per_block: количество строк в базовом блоке
    - overlap: перекрытие блоков
    - threshold: фиксированный порог сходства (если None, вычисляется адаптивно)
    - adaptive_percentile: процентиль для адаптивного порога
    - use_weighted_score: если True, использует взвешенную оценку (dense+sparse+colbert) через compute_score, иначе использует косинусное сходство dense-векторов.
    - weights: веса для [dense, sparse, colbert] при use_weighted_score=True
    """
    # 1. Разбиваем на блоки
    blocks = split_into_blocks(text, lines_per_block, overlap)
    if not blocks:
        return []

    # 2. Получаем dense-эмбеддинги (нужны для большинства операций)
    embs = get_embeddings(blocks, model)

    if use_weighted_score:
        def similarity_fn(emb1_dict, emb2_dict):
            """
            Вычисляет взвешенное сходство между двумя наборами эмбеддингов.
            emb1_dict, emb2_dict: словари с ключами 'dense_vecs' и 'lexical_weights'
            """
            # Dense сходство (косинусное)
            dense_sim = cosine_similarity([emb1_dict['dense_vecs']], [emb2_dict['dense_vecs']])[0][0]
            
            # Sparse сходство (inner product для общих токенов)
            weights1 = emb1_dict['lexical_weights']
            weights2 = emb2_dict['lexical_weights']
            
            common_tokens = set(weights1.keys()) & set(weights2.keys())
            sparse_sim = sum(weights1[token] * weights2[token] for token in common_tokens)
            
            # Взвешенная комбинация
            w_dense, w_sparse = weights  # weights определены выше как [w_dense, w_sparse]
            combined = (w_dense * dense_sim + w_sparse * sparse_sim) / (w_dense + w_sparse)
            
            return combined
        if threshold is None:
            similarities = []
            for i in range(len(blocks)-1):
                sim = similarity_fn(
                    {'dense_vecs': embs['dense_vecs'][i], 'lexical_weights': embs['lexical_weights'][i]},
                    {'dense_vecs': embs['dense_vecs'][i+1], 'lexical_weights': embs['lexical_weights'][i+1]}
                )
                similarities.append(sim)
            try:
                threshold = np.percentile(similarities, adaptive_percentile)
            except Exception as e:
                threshold = 0.8
        chunks = group_blocks_by_similarity_weighted(blocks, embs, threshold, similarity_fn)
    else:
        def similarity_fn(v1, v2):
            return cosine_similarity([v1], [v2])[0][0]
        if threshold is None:
            similarities = []
            for i in range(len(embs)-1):
                sim = cosine_similarity([embs[i]], [embs[i+1]])[0][0]
                similarities.append(sim)
            try:
                threshold = np.percentile(similarities, adaptive_percentile)
            except Exception as e:
                threshold = 0.8
        chunks = group_blocks_by_similarity(blocks, embs, threshold, similarity_fn)

    # 5. Группировка
    return chunks

# Пример использования
def split(model, text, use_weighted_score=True):
    chunks = semantic_chunking_with_bgem3(
        text,
        model,
        lines_per_block=5,       # возьмём небольшие блоки, чтобы точнее捕捉ить границы
        overlap=0,
        adaptive_percentile=70,    # более чувствительный порог (меньше процентиль -> больше чанков)
        use_weighted_score=use_weighted_score
    )

    for i, chunk in enumerate(chunks):
        print(f"\n--- Чанк {i+1} ---\n{chunk}")
        print("="*50)
    return chunks

if __name__ == "__main__":
    with open("ill.md", "r") as md:
        text = md.read()
    model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
    #model = SentenceTransformer("Qwen3-Embedding-0.6B")
    chunks = split(model, text, use_weighted_score=True)
