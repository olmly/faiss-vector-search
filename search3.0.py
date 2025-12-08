import os
import numpy as np
import torch
import time
import faiss
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings('ignore')

class BGEWithPrecomputedVectors:
    def __init__(self, model_path='./bge-m3-essential', vector_file='./vectornew.txt'):
        """
        初始化本地BGE-M3模型和预计算的向量
        Args:
            model_path: 本地模型路径
            vector_file: 包含预计算向量的文本文件路径
        """
        print("=" * 60)
        print("BGE-M3 + 预计算向量搜索系统")
        print("=" * 60)
        
        self.model_path = model_path
        self.vector_file = vector_file
        self.documents = []
        self.vectors = None
        self.faiss_index = None
        self.dimension = 1024  # BGE-M3向量维度为1024
        
        # 步骤1: 加载本地模型
        self.load_local_model()
        
        # 步骤2: 从文件中加载预计算的向量
        self.load_precomputed_vectors()
    
    def load_local_model(self):
        """加载本地BGE-M3模型"""
        print("\n1. 正在加载本地BGE-M3模型...")
        start_time = time.time()
        
        try:
            # 加载模型
            self.model = SentenceTransformer(
                self.model_path,
                trust_remote_code=True,
                device='cpu'  # 如果有GPU可以改为'cuda'
            )
            
            # 测试模型是否能正常工作
            test_text = "测试文本"
            test_embedding = self.model.encode(test_text, normalize_embeddings=True)
            self.dimension = len(test_embedding)
            
            load_time = time.time() - start_time
            print(f" 模型加载成功！")
            print(f"   耗时: {load_time:.2f}秒")
            print(f"   向量维度: {self.dimension}")
            print(f"   设备: {self.model.device}")
            
        except Exception as e:
            print(f" 模型加载失败: {e}")
            print("尝试使用更基础的加载方式...")
            
            # 备用加载方式
            try:
                from transformers import AutoTokenizer, AutoModel
                print("使用transformers加载...")
                
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
                self.hf_model = AutoModel.from_pretrained(self.model_path, trust_remote_code=True)
                self.use_huggingface = True
                print(" Transformers模型加载成功！")
            except Exception as e2:
                print(f" 备用加载也失败: {e2}")
                raise
    
    def encode_with_transformers(self, text):
        """使用transformers模型编码文本"""
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            outputs = self.hf_model(**inputs)
            # 使用CLS token的表示
            embeddings = outputs.last_hidden_state[:, 0, :].numpy()
        # 归一化向量
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings[0]
    
    def encode_query(self, query_text):
        """编码查询文本为向量"""
        if hasattr(self, 'use_huggingface') and self.use_huggingface:
            query_vector = self.encode_with_transformers(query_text).reshape(1, -1)
        else:
            query_vector = self.model.encode([query_text], normalize_embeddings=True, convert_to_numpy=True)
        return query_vector
    
    def load_precomputed_vectors(self):
        """从文件中加载预计算的向量"""
        print(f"\n2. 正在加载预计算向量文件: {self.vector_file}")
        
        if not os.path.exists(self.vector_file):
            print(f" 文件不存在: {self.vector_file}")
            return
        
        start_time = time.time()
        
        with open(self.vector_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 解析文件内容
        documents = []
        vectors_list = []
        
        # 按Index分割内容
        sections = content.split('--------------------------------------------------------------------------------')
        
        for section in sections:
            if 'Index:' not in section:
                continue
                
            # 提取Index
            lines = section.strip().split('\n')
            if len(lines) < 2:
                continue
                
            # 提取文本
            text_line = None
            for line in lines:
                if line.startswith('Text:'):
                    text_line = line
                    break
            
            if text_line:
                # 提取文本内容
                text = text_line[5:].strip()  # 移除"Text:"前缀
                documents.append(text)
                
                # 查找向量行
                vector_str = None
                for line in lines:
                    if line.startswith('Vector[1024]:'):
                        vector_str = line
                        break
                
                if vector_str:
                    # 提取向量数据
                    vector_data = vector_str.replace('Vector[1024]:', '').strip()
                    # 将字符串转换为浮点数列表
                    vector = np.array([float(x) for x in vector_data.split()], dtype=np.float32)
                    
                    # 归一化向量（与查询向量一致）
                    norm = np.linalg.norm(vector)
                    if norm > 0:
                        vector = vector / norm
                    
                    vectors_list.append(vector)
                else:
                    print(f"警告: 未找到Index {len(documents)}的向量数据")
        
        if documents and vectors_list:
            self.documents = documents
            self.vectors = np.array(vectors_list, dtype=np.float32)
            
            print(f" 加载完成!")
            print(f"   文档数量: {len(self.documents)}")
            print(f"   向量数量: {len(self.vectors)}")
            print(f"   向量形状: {self.vectors.shape}")
            print(f"   向量类型: {self.vectors.dtype}")
            
            # 创建FAISS索引（使用内积相似度）
            self.faiss_index = faiss.IndexFlatIP(self.dimension)
            self.faiss_index.add(self.vectors)
            
            print(f"✅ FAISS索引构建完成！")
            print(f"   索引大小: {self.faiss_index.ntotal}")
            print(f"   维度: {self.faiss_index.d}")
            
            load_time = time.time() - start_time
            print(f"   总耗时: {load_time:.2f}秒")
            
            # 显示前几个文档的预览
            print(f"\n 文档预览:")
            for i, doc in enumerate(self.documents[:3]):
                print(f"   [{i}] {doc[:60]}...")
            if len(self.documents) > 3:
                print(f"   ...还有 {len(self.documents)-3} 个文档")
        else:
            print("⚠️ 未找到有效的文档或向量数据")
    
    def search(self, query_text, top_k=1):
        """
        搜索最相似的文档
        Args:
            query_text: 查询文本
            top_k: 返回最相似的K个结果
        Returns:
            搜索结果列表
        """
        if self.faiss_index is None or len(self.documents) == 0:
            print("⚠️ 索引未构建或为空")
            return []
        
        print(f"\n🔍 搜索查询: '{query_text}'")
        
        # 编码查询文本
        start_time = time.time()
        query_vector = self.encode_query(query_text)
        encode_time = time.time() - start_time
        
        print(f"  编码耗时: {encode_time:.4f}秒")
        
        # 确保查询向量是归一化的
        faiss.normalize_L2(query_vector)
        
        # 搜索最相似的向量
        search_start = time.time()
        distances, indices = self.faiss_index.search(query_vector, top_k)
        search_time = time.time() - search_start
        
        total_time = time.time() - start_time
        
        # 处理结果
        results = []
        for i in range(len(indices[0])):
            idx = indices[0][i]
            if idx >= 0 and idx < len(self.documents):  # 有效索引
                similarity = distances[0][i]  # 内积 = 余弦相似度
                
                # 获取预计算的向量
                vector = self.vectors[idx]
                
                result = {
                    'text': self.documents[idx],
                    'index': int(idx),
                    'similarity': float(similarity),
                    'vector': vector,
                    'encode_time': encode_time,
                    'search_time': search_time,
                    'total_time': total_time
                }
                results.append(result)
        
        return results

def main():
    """主程序"""
    # 初始化搜索系统
    search_system = BGEWithPrecomputedVectors(
        model_path='./bge-m3-essential',
        vector_file='./vectornew.txt'
    )
    
    # 交互式搜索
    print("\n" + "=" * 60)
    print("开始交互式搜索")
    print("=" * 60)
    
    # 示例查询（基于vectornew.txt中的内容）
    example_queries = [
        "什么是机器学习？",
        "Python语言有什么特点？",
        "相对论是谁提出的？",
        "DNA的结构是什么样的？",
        "量子力学研究什么？",
        "深度学习是什么？",
        "神经网络如何工作？"
    ]
    
    print("\n 示例查询:")
    for i, query in enumerate(example_queries, 1):
        print(f"  {i}. {query}")
    
    while True:
        print("\n" + "-" * 60)
        print("请输入查询文本（输入 'quit' 或 'exit' 退出）：")
        query = input("> ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("finish！")
            break
        
        if not query:
            print("输入不能为空，请重新输入！")
            continue
        
        try:
            # 搜索最相似文档
            results = search_system.search(query, top_k=3)
            
            if results:
                print("\n" + "=" * 60)
                print(" 搜索结果")
                print("=" * 60)
                
                for i, result in enumerate(results, 1):
                    print(f"\n第 {i} 个结果:")
                    print(f"   原文: {result['text']}")
                    print(f"   索引: {result['index']}")
                    print(f"   相似度: {result['similarity']:.4f}")
                    
                    # 显示向量的前10个维度
                    vector_preview = result['vector'][:10]
                    print(f" 向量前10个维度:")
                    print("[",end = "")
                    for j, val in enumerate(vector_preview):
                        print(f"{val:10.6f},",end = "")
                    print("]")
                    
                    # 显示向量统计信息
                    #print(f"     向量统计:")
                    #print(f"     最小值: {result['vector'].min():.6f}")
                    #print(f"     最大值: {result['vector'].max():.6f}")
                    #print(f"     平均值: {result['vector'].mean():.6f}")
                    #print(f"     范数: {np.linalg.norm(result['vector']):.6f}")
                
                print("\n" + "=" * 60)
                print(f"   性能统计:")
                print(f"   编码时间: {results[0]['encode_time']:.4f}秒")
                print(f"   搜索时间: {results[0]['search_time']:.4f}秒")
                print(f"   总时间: {results[0]['total_time']:.4f}秒")
                print("=" * 60)
            else:
                print(" 未找到相似文档")
                
        except Exception as e:
            print(f" 搜索过程中出错: {e}")
            import traceback
            traceback.print_exc()

def test_specific_queries():
    """测试特定查询"""
    print("\n 运行特定查询测试...")
    
    # 初始化
    search_system = BGEWithPrecomputedVectors(
        model_path='./bge-m3-essential',
        vector_file='./vectornew.txt'
    )
    
    # 测试查询（针对vectornew.txt中的内容）
    test_queries = [
        "机器学习",
        "Python语言",
        "爱因斯坦",
        "DNA",
        "量子力学",
        "深度学习",
        "神经网络"
    ]
    
    print("\n 测试结果:")
    for query in test_queries:
        results = search_system.search(query, top_k=1)
        if results:
            result = results[0]
            print(f"\n查询: '{query}'")
            print(f"  匹配文档 [{result['index']}]: {result['text'][:80]}...")
            print(f"  相似度: {result['similarity']:.4f}")
            print(f"  向量前5维: {result['vector'][:5]}")
        else:
            print(f"\n查询: '{query}' - 未找到匹配")

if __name__ == "__main__":
    # 运行主程序
    main()
    
    # 如果需要测试特定查询，取消下面这行的注释
    # test_specific_queries()