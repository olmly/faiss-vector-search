import numpy as np
import faiss
import os

class FaissInteractiveSearcher:
    def __init__(self, vector_file="vector.txt"):
        self.vector_file = vector_file
        self.index = None
        self.vectors = None  # 初始化为None
        self.texts = []
        self.indices = []
        self.dimension = 0
        self.vectors_loaded = False
        
    def load_vectors(self):
        """从vector.txt文件加载向量和文本"""
        print("📂 正在加载向量文件...")
        
        if not os.path.exists(self.vector_file):
            print(f"❌ 文件 {self.vector_file} 不存在")
            return False
        
        vectors_list = []  # 临时列表
        self.texts = []
        self.indices = []
        
        with open(self.vector_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                parts = line.split('\t')
                if len(parts) >= 3:
                    try:
                        index = int(parts[0])
                        vector_str = parts[1]
                        text = parts[2]
                        
                        vector = [float(x) for x in vector_str.split(',')]
                        
                        self.indices.append(index)
                        vectors_list.append(vector)
                        self.texts.append(text)
                    except ValueError as e:
                        print(f"⚠️  解析行时出错: {line} -> {e}")
                        continue
        
        if not vectors_list:
            print("❌ 没有成功加载任何向量")
            return False
            
        # 转换为numpy数组
        self.vectors = np.array(vectors_list).astype('float32')
        self.dimension = self.vectors.shape[1]
        self.vectors_loaded = True
        
        print(f"✅ 成功加载 {len(self.vectors)} 个向量")
        print(f"📊 向量维度: {self.dimension}")
        return True
    
    def build_index(self):
        """构建FAISS索引"""
        if not self.vectors_loaded or self.vectors is None:
            print("❌ 没有向量可用于构建索引")
            return False
        
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(self.vectors)
        print(f"✅ FAISS索引构建完成，维度: {self.dimension}")
        return True
    
    def search_similar(self, query_vector, top_k=3):
        """查询最相似的向量"""
        if self.index is None:
            print("❌ 索引未构建，请先调用 build_index()")
            return []
        
        query_vector = np.array([query_vector]).astype('float32')
        
        if query_vector.shape[1] != self.dimension:
            print(f"❌ 向量维度不匹配！查询向量: {query_vector.shape[1]}，索引向量: {self.dimension}")
            return []
        
        similarities, result_indices = self.index.search(query_vector, top_k)
        
        results = []
        for i, (similarity, idx) in enumerate(zip(similarities[0], result_indices[0])):
            if idx < len(self.vectors):
                results.append({
                    'rank': i + 1,
                    'similarity': float(similarity),
                    'index': int(self.indices[idx]),
                    'vector': self.vectors[idx].tolist(),
                    'text': self.texts[idx]
                })
        
        return results
    
    def parse_vector_input(self, input_str):
        """解析用户输入的向量字符串"""
        try:
            input_str = input_str.strip('[]').replace(' ', '')
            vector = [float(x) for x in input_str.split(',')]
            return vector
        except ValueError as e:
            print(f"❌ 向量格式错误: {e}")
            return None
    
    def start_interactive_search(self):
        """启动交互式查询"""
        print("🚀 FAISS 向量搜索系统启动")
        print("=" * 60)
        
        if not self.load_vectors():
            return
        
        if not self.build_index():
            return
        
        print("\n🎯 系统就绪！开始查询...")
        print("📝 输入格式说明:")
        print("   - 向量格式: 0.1,0.2,0.3,0.4,0.5,0.6")
        print("   - 或者: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]")
        print("   - 输入 'quit' 或 'exit' 退出系统")
        print("   - 输入 'demo' 查看示例查询")
        print("=" * 60)
        
        while True:
            try:
                user_input = input("\n🔍 请输入查询向量: ").strip()
                
                if user_input.lower() in ['quit', 'exit', '退出']:
                    print("👋 再见！")
                    break
                
                if user_input.lower() == 'demo':
                    self.show_demo_queries()
                    continue
                
                if not user_input:
                    continue
                
                query_vector = self.parse_vector_input(user_input)
                if query_vector is None:
                    print("❌ 请输入有效的向量格式")
                    continue
                
                if len(query_vector) != self.dimension:
                    print(f"❌ 向量维度错误！期望: {self.dimension}，实际: {len(query_vector)}")
                    continue
                
                print(f"\n🔎 正在搜索最相似的向量...")
                results = self.search_similar(query_vector, top_k=3)
                self.display_results(results, query_vector)
                
            except KeyboardInterrupt:
                print("\n👋 用户中断，再见！")
                break
            except Exception as e:
                print(f"❌ 发生错误: {e}")
    
    def show_demo_queries(self):
        """显示示例查询"""
        if not self.vectors_loaded:
            print("❌ 数据未加载，无法显示示例")
            return
            
        print("\n📋 示例查询:")
        print("-" * 40)
        
        if len(self.vectors) > 0:
            for i in range(min(3, len(self.vectors))):
                vector_str = ",".join([f"{x:.1f}" for x in self.vectors[i]])
                print(f"  {vector_str}    # 类似 '{self.texts[i][:20]}...'")
    
    def display_results(self, results, query_vector):
        """显示查询结果"""
        if not results:
            print("❌ 未找到相似的结果")
            return
        
        print(f"\n✅ 找到 {len(results)} 个相似结果:")
        print("=" * 80)
        print(f"📐 查询向量: {[f'{x:.4f}' for x in query_vector]}")
        print("=" * 80)
        
        for result in results:
            print(f"🏆 排名: {result['rank']}")
            print(f"   📈 相似度: {result['similarity']:.6f}")
            print(f"   🔢 索引: {result['index']}")
            print(f"   📊 向量: {[f'{x:.6f}' for x in result['vector']]}")
            print(f"   📝 内容: {result['text']}")
            print("-" * 80)
    
    def show_database_info(self):
        """显示数据库信息 - 修复版本"""
        if not self.vectors_loaded or self.vectors is None:
            print("   向量数量: 0 (数据未加载)")
            return
            
        print(f"   向量数量: {len(self.vectors)}")
        print(f"   向量维度: {self.dimension}")
        if self.texts:
            print(f"   文本示例:")
            for i, text in enumerate(self.texts[:3]):
                print(f"     {i}. {text}")

def main():
    """主函数 - 修复版本"""
    searcher = FaissInteractiveSearcher("vector.txt")
    
    print("🎯 FAISS 向量相似度搜索系统")
    print("   基于你的 vector.txt 文件")
    
    # 先加载数据，再显示信息
    if searcher.load_vectors():
        searcher.show_database_info()
        searcher.start_interactive_search()
    else:
        print("❌ 无法加载向量数据")

if __name__ == "__main__":
    try:
        import faiss
        import numpy as np
    except ImportError as e:
        print(f"❌ 缺少依赖: {e}")
        print("请安装: pip install faiss-cpu numpy")
        exit(1)
    
    main()