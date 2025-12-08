import numpy as np
from sentence_transformers import SentenceTransformer
import json

def create_sentence_vectors(input_file, output_file, model_name='all-MiniLM-L6-v2'):
    """使用预训练模型创建句子向量"""
    
    # 加载预训练模型
    model = SentenceTransformer(model_name)
    
    # 读取文本
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    # 生成向量
    vectors = model.encode(lines)
    
    # 保存向量
    output_data = {
        "model": model_name,
        "dimension": vectors.shape[1],
        "data": []
    }
    
    for i, (vector, text) in enumerate(zip(vectors, lines)):
        output_data["data"].append({
            "index": i,
            "vector": vector.tolist(),
            "text": text
        })
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"使用模型: {model_name}")
    print(f"向量维度: {vectors.shape[1]}")
    print(f"生成向量数: {len(lines)}")
    
    return output_data

# 使用示例
if __name__ == "__main__":
    create_sentence_vectors("word.txt", "vector.json")