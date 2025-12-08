import os
import numpy as np
import torch
import time
import faiss
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings('ignore')

class BGEWithFAISSSearch:
    def __init__(self, model_path='./bge-m3-essential', vector_file='./vectornew.txt'):
        """
        初始化本地BGE-M3模型和FAISS索引
        Args:
            model_path: 本地模型路径
            vector_file: 文本文件路径
        """
        print("=" * 60)
        print("BGE-M3 + FAISS 向量搜索系统")
        print("=" * 60)
        
        self.model_path = model_path
        self.vector_file = vector_file
        self.documents = []
        self.vectors = None
        self.faiss_index = None
        self.dimension = 1024  # BGE-M3向量维度为1024
        
        # 步骤1: 加载本地模型
        self.load_local_model()
        
        # 步骤2: 处理文本文件并构建FAISS索引
        self.build_faiss_index()
    
    def load_local_model(self):
        """加载本地BGE-M3模型"""
        print("\n1. 正在加载本地BGE-M3模型...")
        start_time = time.time()
        
        try:
            # 检查模型文件是否存在
            model_files = os.listdir(self.model_path)
            print(f"模型目录内容: {model_files[:5]}...")  # 显示前5个文件
            
            # 加载模型
            self.model = SentenceTransformer(
                self.model_path,
                trust_remote_code=True,
                device='cpu'  # 如果有GPU可以改为'cuda'
            )
            
            # 测试模型是否能正常工作
            test_text = "测试文本"
            test_embedding = self.model.encode(test_text)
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
                
                # 查找配置文件
                config_file = None
                for file in os.listdir(self.model_path):
                    if 'config.json' in file:
                        config_file = os.path.join(self.model_path, file)
                        break
                
                if config_file:
                    print(f"找到配置文件: {config_file}")
                    self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
                    self.hf_model = AutoModel.from_pretrained(self.model_path, trust_remote_code=True)
                    self.use_huggingface = True
                    print(" Transformers模型加载成功！")
                else:
                    raise FileNotFoundError("未找到模型配置文件")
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
        return embeddings[0]
    
    def encode_texts(self, texts, batch_size=8):
        """批量编码文本为向量"""
        print(f"正在编码 {len(texts)} 个文本...")
        start_time = time.time()
        
        if hasattr(self, 'use_huggingface') and self.use_huggingface:
            # 使用transformers编码
            embeddings = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                batch_embeddings = []
                for text in batch:
                    embedding = self.encode_with_transformers(text)
                    batch_embeddings.append(embedding)
                embeddings.extend(batch_embeddings)
                
                if (i // batch_size) % 10 == 0:
                    print(f"  已编码 {min(i+batch_size, len(texts))}/{len(texts)} 个文本")
        else:
            # 使用sentence-transformers编码
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,  # 归一化向量，便于余弦相似度计算
                convert_to_numpy=True
            )
        
        encode_time = time.time() - start_time
        print(f"编码完成！耗时: {encode_time:.2f}秒")
        return np.array(embeddings, dtype=np.float32)
    
    def read_documents(self):
        """读取文本文件"""
        print(f"\n2. 正在读取文档文件: {self.vector_file}")
        
        if not os.path.exists(self.vector_file):
            print(f" 文件不存在: {self.vector_file}")
            return []
        
        with open(self.vector_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 按行分割，过滤空行
        documents = [line.strip() for line in content.split('\n') if line.strip()]
        print(f"   读取到 {len(documents)} 个文档")
        
        # 显示前几个文档
        for i, doc in enumerate(documents[:3]):
            print(f"   文档{i+1}: {doc[:50]}...")
        if len(documents) > 3:
            print(f"   ...还有 {len(documents)-3} 个文档")
        
        return documents
    
    def build_faiss_index(self):
        """构建FAISS索引"""
        print(f"\n3. 构建FAISS向量索引...")
        
        # 读取文档
        self.documents = self.read_documents()
        
        if not self.documents:
            print("⚠️ 没有文档可处理")
            return
        
        # 编码所有文档为向量
        start_time = time.time()
        self.vectors = self.encode_texts(self.documents)
        
        print(f"向量矩阵形状: {self.vectors.shape}")
        print(f"向量类型: {self.vectors.dtype}")
        
        # 创建FAISS索引（使用内积相似度，因为向量已经归一化）
        # 内积 = 余弦相似度（因为向量是归一化的）
        self.faiss_index = faiss.IndexFlatIP(self.dimension)
        
        # 添加向量到索引
        self.faiss_index.add(self.vectors)
        
        build_time = time.time() - start_time
        print(f"✅ FAISS索引构建完成！")
        print(f"   总耗时: {build_time:.2f}秒")
        print(f"   索引大小: {self.faiss_index.ntotal}")
        print(f"   维度: {self.faiss_index.d}")
    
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
        
        print(f"\n🔍 搜索查询: {query_text}")
        
        # 编码查询文本
        start_time = time.time()
        
        if hasattr(self, 'use_huggingface') and self.use_huggingface:
            query_vector = self.encode_with_transformers(query_text).reshape(1, -1)
        else:
            query_vector = self.model.encode([query_text], convert_to_numpy=True)
        
        # 确保向量是归一化的（FAISS内积搜索需要）
        faiss.normalize_L2(query_vector)
        
        # 搜索最相似的向量
        distances, indices = self.faiss_index.search(query_vector, top_k)
        
        search_time = time.time() - start_time
        
        # 处理结果
        results = []
        for i in range(len(indices[0])):
            idx = indices[0][i]
            if idx >= 0 and idx < len(self.documents):  # 有效索引
                similarity = distances[0][i]  # 内积 = 余弦相似度
                
                # 获取向量（需要重新获取原始向量）
                vector = self.vectors[idx]
                
                result = {
                    'text': self.documents[idx],
                    'index': int(idx),
                    'similarity': float(similarity),
                    'vector': vector,
                    'search_time': search_time
                }
                results.append(result)
        
        return results
    
    def save_index(self, index_path='faiss_index.bin'):
        """保存FAISS索引到文件"""
        if self.faiss_index:
            faiss.write_index(self.faiss_index, index_path)
            print(f"✅ FAISS索引已保存到: {index_path}")
    
    def load_index(self, index_path='faiss_index.bin', documents_path='documents.npy'):
        """从文件加载FAISS索引"""
        if os.path.exists(index_path):
            self.faiss_index = faiss.read_index(index_path)
            print(f"✅ FAISS索引已从 {index_path} 加载")
            
            # 加载文档
            if os.path.exists(documents_path):
                self.documents = np.load(documents_path, allow_pickle=True).tolist()
                self.vectors = np.load(documents_path.replace('.npy', '_vectors.npy'))
                print(f"✅ 文档数据已加载，共 {len(self.documents)} 个文档")
            return True
        return False

def main():
    """主程序"""
    # 初始化搜索系统
    search_system = BGEWithFAISSSearch(
        model_path='./bge-m3-essential',
        vector_file='./vectornew.txt'
    )
    
    # 交互式搜索
    print("\n" + "=" * 60)
    print("开始交互式搜索")
    print("=" * 60)
    
    # 示例查询
    example_queries = [
        "什么是机器学习？",
        "Python语言有什么特点？",
        "相对论是谁提出的？",
        "DNA的结构是什么样的？",
        "量子力学研究什么？"
    ]
    
    print("\n 示例查询:")
    for i, query in enumerate(example_queries, 1):
        print(f"  {i}. {query}")
    
    while True:
        print("\n" + "-" * 60)
        print("请输入查询文本（输入 'quit' 或 'exit' 退出）：")
        query = input("> ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("感谢使用，再见！")
            break
        
        if not query:
            print("输入不能为空，请重新输入！")
            continue
        
        try:
            # 搜索最相似文档
            results = search_system.search(query, top_k=1)
            
            if results:
                result = results[0]
                
                print("\n" + "=" * 60)
                print("🏆 搜索结果")
                print("=" * 60)
                print(f" 原文: {result['text']}")
                print(f" 索引: {result['index']}")
                print(f" 相似度: {result['similarity']:.4f}")
                print(f"⚡ 搜索耗时: {result['search_time']:.4f}秒")
                print(f" 向量维度: {len(result['vector'])}")
                print(f" 向量前10个值:")
                vector_preview = result['vector'][:10]
                for i, val in enumerate(vector_preview):
                    print(f"     [{i:2d}] {val:8.6f}")
                print("=" * 60)
            else:
                print(" 未找到相似文档")
                
        except Exception as e:
            print(f" 搜索过程中出错: {e}")
            import traceback
            traceback.print_exc()

def test_system():
    """测试系统功能"""
    print("\n 运行系统测试...")
    
    # 初始化
    search_system = BGEWithFAISSSearch(
        model_path='./bge-m3-essential',
        vector_file='./vectornew.txt'
    )
    
    # 测试查询
    test_queries = [
        "机器学习",
        "Python编程",
        "爱因斯坦理论",
        "DNA双螺旋",
        "神经网络学习"
    ]
    
    print("\n 测试结果:")
    for query in test_queries:
        results = search_system.search(query, top_k=1)
        if results:
            result = results[0]
            print(f"\n查询: '{query}'")
            print(f"  匹配: [{result['index']}] {result['text'][:60]}...")
            print(f"  相似度: {result['similarity']:.4f}")
        else:
            print(f"\n查询: '{query}' - 未找到匹配")

if __name__ == "__main__":
    # 安装提示
    
    
    # 如果需要测试，取消下面这行的注释
    # test_system()
    
    # 运行主程序
    main()