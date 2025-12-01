import numpy as np
import faiss
import re
from sklearn.preprocessing import normalize

def parse_vector_data(file_path):
    """解析vectornew.txt文件，提取索引、文本和向量"""
    indices = []
    texts = []
    vectors = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 使用正则表达式匹配每个记录
    records = re.split(r'-{80,}', content)
    
    for record in records:
        if not record.strip():
            continue
            
        # 提取索引
        index_match = re.search(r'Index:\s*(\d+)', record)
        if not index_match:
            continue
            
        index = int(index_match.group(1))
        
        # 提取文本
        text_match = re.search(r'Text:\s*(.+?)(?=\nVector|\n-|$)', record, re.DOTALL)
        if not text_match:
            continue
            
        text = text_match.group(1).strip()
        
        # 提取向量
        vector_match = re.search(r'Vector\[1024\]:\s*([\d\s\.\-eE]+)', record, re.DOTALL)
        if not vector_match:
            continue
            
        # 将向量字符串转换为numpy数组
        vector_str = vector_match.group(1).strip()
        # 处理可能的换行符和多个空格
        vector_str = vector_str.replace('\n', ' ')
        vector_values = []
        
        for val in vector_str.split():
            if val.strip():  # 跳过空字符串
                try:
                    vector_values.append(float(val))
                except ValueError:
                    print(f"警告: 无法转换值 '{val}' 为浮点数")
        
        # 确保向量有1024个维度
        if len(vector_values) != 1024:
            print(f"警告: 索引 {index} 的向量维度为 {len(vector_values)}，而不是1024")
            continue
        
        vector = np.array(vector_values, dtype=np.float32)
        
        indices.append(index)
        texts.append(text)
        vectors.append(vector)
    
    return indices, texts, np.array(vectors)

def build_faiss_index(vectors):
    """构建FAISS索引并进行归一化处理"""
    # 归一化向量（余弦相似度需要归一化）
    vectors_normalized = normalize(vectors, axis=1, norm='l2')
    
    # 创建FAISS索引（内积相似度，因为我们已经归一化了）
    dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(dimension)  # 内积索引
    
    # 添加到索引
    index.add(vectors_normalized)
    
    return index, vectors_normalized

def find_nearest_vector(query_index, indices, texts, vectors, faiss_index, normalized_vectors):
    """查找与查询向量最相似的向量"""
    # 检查查询索引是否有效
    if query_index not in indices:
        print(f"错误: 索引 {query_index} 不存在")
        return None
    
    # 获取查询向量的原始位置
    query_idx = indices.index(query_index)
    query_vector = normalized_vectors[query_idx].reshape(1, -1)
    
    # 在FAISS中搜索（查找前k个最相似的，包括自身）
    k = 5  # 查找前5个最相似的
    distances, indices_result = faiss_index.search(query_vector, k)
    
    # 最相似的应该是自身（距离为1），所以我们取第二个
    # 但为了安全，我们排除自身
    result_idx = None
    result_distance = 0
    
    for i in range(k):
        idx_in_result = indices_result[0][i]
        if idx_in_result != query_idx:  # 排除自身
            result_idx = idx_in_result
            result_distance = distances[0][i]
            break
    
    if result_idx is None:
        print("错误: 没有找到其他相似的向量")
        return None
    
    # 获取结果信息
    result_index = indices[result_idx]
    result_text = texts[result_idx]
    result_vector = vectors[result_idx]
    
    return {
        'index': result_index,
        'text': result_text,
        'vector_head': result_vector[:10],  # 前10个值
        'similarity': result_distance,
        'original_index': query_index,
        'original_text': texts[query_idx]
    }

def main():
    # 文件路径
    file_path = "vectornew.txt"
    
    # 解析数据
    print("正在解析数据...")
    indices, texts, vectors = parse_vector_data(file_path)
    
    print(f"成功解析 {len(indices)} 个向量:")
    for i in indices:
        print(f"  索引 {i}: {texts[indices.index(i)][:50]}...")
    
    # 构建FAISS索引
    print("\n正在构建FAISS索引...")
    faiss_index, normalized_vectors = build_faiss_index(vectors)
    
    # 用户交互
    print("\n" + "="*60)
    print("向量相似度搜索系统")
    print("="*60)
    
    while True:
        try:
            # 获取用户输入的查询索引
            user_input = input("\n请输入要查询的向量索引 (输入 'q' 退出): ").strip()
            
            if user_input.lower() == 'q':
                print("感谢使用，再见！")
                break
            
            query_index = int(user_input)
            
            # 查找最相似的向量
            result = find_nearest_vector(
                query_index, indices, texts, vectors, 
                faiss_index, normalized_vectors
            )
            
            if result:
                print("\n" + "="*60)
                print("查询结果:")
                print("="*60)
                print(f"原始向量 (索引 {result['original_index']}):")
                print(f"  文本: {result['original_text']}")
                print()
                print(f"最相似的向量:")
                print(f"  索引: {result['index']}")
                print(f"  文本: {result['text']}")
                print(f"  余弦相似度: {result['similarity']:.4f}")
                print(f"  向量前10个值:")
                for i, val in enumerate(result['vector_head']):
                    print(f"    [{i}]: {val:.6f}")
                print("="*60)
            else:
                print("未找到结果或发生错误")
                
        except ValueError:
            print("错误: 请输入有效的数字索引")
        except KeyboardInterrupt:
            print("\n程序被用户中断")
            break
        except Exception as e:
            print(f"发生错误: {e}")

if __name__ == "__main__":
    main()