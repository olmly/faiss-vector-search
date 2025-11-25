
import faiss
import numpy as np
import argparse  # 用于解析命令行参数

class FaissSearcher:
    def __init__(self, dimension):
        self.dimension = dimension
        self.index = faiss.IndexFlatL2(dimension)  # L2距离索引
        self.vectors = []  # 存储原始向量（来自txt文件）

    def add_vectors(self, vectors):
        """添加向量到索引"""
        if not vectors:
            raise ValueError("向量列表不能为空")
        vectors_np = np.array(vectors, dtype=np.float32)
        if vectors_np.shape[1] != self.dimension:
            raise ValueError(f"向量维度必须为 {self.dimension}")
        self.index.add(vectors_np)
        self.vectors.extend(vectors)
        print(f"已添加 {len(vectors)} 个向量，总向量数：{self.index.ntotal}")

    def search_nearest(self, query_vector, k=1):
        """检索最接近的向量"""
        if not self.vectors:
            raise ValueError("请先添加向量到索引")
        query_np = np.array([query_vector], dtype=np.float32)
        if query_np.shape[1] != self.dimension:
            raise ValueError(f"查询向量维度必须为 {self.dimension}")
        distances, indices = self.index.search(query_np, k)
        results = []
        for i in range(k):
            idx = indices[0][i]
            dist = distances[0][i]
            results.append({
                "index": int(idx),  # 向量在txt文件中的行号（从0开始）
                "distance": float(dist),
                "vector": self.vectors[idx]
            })
        return results

def load_vectors_from_txt(file_path):
    """从txt文件加载向量（每行一个向量，逗号分隔）"""
    vectors = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue  # 跳过空行
            try:
                vector = [float(x) for x in line.split(',')]
                vectors.append(vector)
            except ValueError:
                print(f"警告：跳过无效行 '{line}'（格式错误）")
    if not vectors:
        raise ValueError(f"文件 {file_path} 中未找到有效向量")
    return vectors

if __name__ == "__main__":
    # 1. 解析命令行参数（接收用户输入的查询向量）
    parser = argparse.ArgumentParser(description="输入查询向量（用逗号分隔，如：1.1,2.1,3.1）")
    parser.add_argument("--query", required=True, help="查询向量，格式：数字1,数字2,...,数字n")
    args = parser.parse_args()

    # 2. 配置参数（向量维度需与txt文件一致）
    TXT_FILE_PATH = "vector.txt"  # 向量数据文件路径
    # 从输入向量解析维度（自动适配，无需硬编码）
    try:
        QUERY_VECTOR = [float(x.strip()) for x in args.query.split(',')]
        VECTOR_DIMENSION = len(QUERY_VECTOR)
        if VECTOR_DIMENSION == 0:
            raise ValueError("查询向量不能为空")
    except ValueError:
        raise ValueError("查询向量格式错误，请使用逗号分隔的数字（如：1.1,2.1,3.1）")

    # 3. 从txt文件加载向量
    print(f"从 {TXT_FILE_PATH} 加载向量...")
    vectors = load_vectors_from_txt(TXT_FILE_PATH)

    # 4. 初始化检索器并添加向量
    searcher = FaissSearcher(dimension=VECTOR_DIMENSION)
    searcher.add_vectors(vectors)

    # 5. 检索最接近的向量
    print(f"\n查询向量：{QUERY_VECTOR}")
    nearest = searcher.search_nearest(QUERY_VECTOR)

    # 6. 输出结果
    print("最接近的向量：")
    print(f"在txt文件中的行号（从0开始）：{nearest[0]['index']}")
    print(f"距离：{nearest[0]['distance']}")
    print(f"向量值：{nearest[0]['vector']}")


