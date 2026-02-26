from pymilvus import (
    connections, Collection, CollectionSchema, FieldSchema, DataType,
    utility, AnnSearchRequest, RRFRanker
)
import numpy as np
from FlagEmbedding import BGEM3FlagModel
import json
import os
import split

model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)
connections.connect(host='localhost', port='19530')

def make(file, collection_name):
    #collection_name = "rec_" + collection_name.replace("КР", "").replace(".md", "")
    collection_name = "rus_" + collection_name.replace(".md", "")
    with open(file, "r") as file:
        text = file.read()
    
    chunks = split.split(model, text)
    
    # Получаем эмбеддинги для всех чанков
    # Нам нужны и dense, и sparse для гибридного поиска
    embeddings = model.encode(
        chunks, 
        return_dense=True, 
        return_sparse=True, 
        return_colbert_vecs=False  # ColBERT не нужен для Milvus
    )
    
    dense_vectors = embeddings['dense_vecs']  # плотные векторы
    sparse_vectors = embeddings['lexical_weights']  # разреженные веса (для каждого чанка - dict {token_id: weight})
    
    # Удаляем старую коллекцию, если есть
    if utility.has_collection(collection_name):
        Collection(collection_name).drop()
    
    # Определяем схему коллекции
    # Нам нужно хранить: id, текст, dense вектор, sparse вектор
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=1024),  # BGE-M3 dense размер 1024
        FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),  # специальный тип для разреженных векторов
    ]
    
    schema = CollectionSchema(fields, description="Medical documents with hybrid search")
    collection = Collection(name=collection_name, schema=schema)
    
    # ================== 4. СОЗДАНИЕ ИНДЕКСОВ ==================
    
    # Индекс для dense векторов (косинусное сходство)
    dense_index = {
        "index_type": "IVF_FLAT",
        "metric_type": "COSINE",
        "params": {"nlist": 128}
    }
    collection.create_index("dense_vector", dense_index)
    
    # Индекс для sparse векторов (inner product - как в BGE-M3)
    sparse_index = {
        "index_type": "SPARSE_INVERTED_INDEX",
        "metric_type": "IP"  # inner product
    }
    collection.create_index("sparse_vector", sparse_index)
    
    print("Индексы созданы")
    
    # ================== 5. ВСТАВКА ДАННЫХ ==================
    
    # Подготавливаем данные для вставки
    # Milvus ожидает списки значений для каждого поля
    data = [
        chunks,  # тексты
        dense_vectors.tolist(),  # dense векторы как список списков
        sparse_vectors  # разреженные векторы как список dict
    ]
    
    # Вставляем
    insert_result = collection.insert(data)
    print(f"Вставлено {len(chunks)} чанков")
    
    # Сбрасываем индекс (после вставки)
    collection.flush()

for file in os.listdir(os.path.join(os.getcwd(), "md_russco")):
    path = os.path.join(os.path.join(os.getcwd(), "md_russco"), file)
    make(path, file)
    
# После завершения работы
connections.disconnect('localhost')
