import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import re

def preprocess_text(text):
    """文本预处理"""
    # 简单的清洗：转换为小写，去除特殊字符
    text = re.sub(r'[^\w\s]', ' ', text.lower())
    return text.strip()

def generate_and_save_vectors(input_file, output_file):
    """生成向量并保存到文件"""
    
    print("步骤1: 读取原始文本文件...")
    # 步骤1: 从word.txt读取数据
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    print(f"读取到 {len(lines)} 条文本")
    
    print("步骤2: 文本预处理...")
    # 步骤2: 文本预处理
    processed_lines = [preprocess_text(line) for line in lines]
    
    print("步骤3: 创建TF-IDF向量器...")
    # 步骤3: 创建向量器
    vectorizer = TfidfVectorizer(
        max_features=300,      # 控制向量维度
        min_df=1,              # 词至少出现在1个文档中
        max_df=0.85,           # 词最多出现在85%的文档中
        stop_words='english'   # 移除英文停用词
    )
    
    print("步骤4: 生成TF-IDF向量...")
    # 步骤4: 生成向量
    vectors = vectorizer.fit_transform(processed_lines)
    feature_names = vectorizer.get_feature_names_out()
    
    print(f"向量维度: {len(feature_names)}")
    
    print("步骤5: 写入vector.txt文件...")
    # 步骤5: 写入vector.txt文件
    with open(output_file, 'w', encoding='utf-8') as f:
        # 写入文件头
        f.write("# 向量数据库文件\n")
        f.write("# 格式: 索引\\t向量(逗号分隔)\\t文本内容\n")
        f.write(f"# 总文档数: {len(lines)}, 向量维度: {len(feature_names)}\n")
        f.write("# 特征词: " + ", ".join(feature_names[:20]) + "...\n\n")
        
        # 写入数据行
        for i, (vector, original_text) in enumerate(zip(vectors, lines)):
            # 将稀疏向量转换为稠密向量，并格式化为逗号分隔的字符串
            vector_dense = vector.toarray()[0]
            vector_str = ",".join([f"{x:.6f}" for x in vector_dense])
            
            # 写入: 索引 + 向量 + 原始文本
            f.write(f"{i}\t{vector_str}\t{original_text}\n")
    
    print("步骤6: 完成!")
    print(f"✅ 向量文件已保存到: {output_file}")
    print(f"📊 统计信息:")
    print(f"   - 文档数量: {len(lines)}")
    print(f"   - 向量维度: {len(feature_names)}")
    print(f"   - 特征词示例: {', '.join(feature_names[:5])}...")
    
    return vectorizer, vectors

# 使用示例
if __name__ == "__main__":
    generate_and_save_vectors("word.txt", "vector.txt")