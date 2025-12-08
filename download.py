# direct_download.py
import requests
import os
import sys
from tqdm import tqdm

def download_file_direct(url, save_path):
    """直接下载文件，不使用LFS"""
    try:
        print(f"正在下载: {save_path}")
        
        # 创建目录
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # 下载文件
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()
        
        # 获取文件大小
        total_size = int(response.headers.get('content-length', 0))
        
        # 下载并显示进度
        with open(save_path, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True, 
                     desc=os.path.basename(save_path)[:30], leave=True) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        
        print(f"✓ 下载完成: {save_path} ({total_size/1024/1024:.2f} MB)")
        return True
        
    except Exception as e:
        print(f"✗ 下载失败: {e}")
        return False

def main():
    model_dir = "bge-m3-essential"
    
    # BGE-M3模型最简必需文件列表
    # 注意：这里使用"resolve/main"而不是"raw/main"，因为模型文件需要原始内容
    essential_files = [
        # 1. 配置文件 (必须)
        ("config.json", "https://hf-mirror.com/BAAI/bge-m3/resolve/main/config.json"),
        ("sentence_bert_config.json", "https://hf-mirror.com/BAAI/bge-m3/resolve/main/sentence_bert_config.json"),
        ("tokenizer_config.json", "https://hf-mirror.com/BAAI/bge-m3/resolve/main/tokenizer_config.json"),
        ("special_tokens_map.json", "https://hf-mirror.com/BAAI/bge-m3/resolve/main/special_tokens_map.json"),
        
        # 2. 词汇表文件 (必须)
        ("vocab.txt", "https://hf-mirror.com/BAAI/bge-m3/raw/main/vocab.txt"),
        
        # 3. Sentence Transformers配置 (必须)
        ("modules.json", "https://hf-mirror.com/BAAI/bge-m3/resolve/main/modules.json"),
        ("config_sentence_transformers.json", "https://hf-mirror.com/BAAI/bge-m3/resolve/main/config_sentence_transformers.json"),
        
        # 4. Tokenizer文件 (必须)
        ("tokenizer.json", "https://hf-mirror.com/BAAI/bge-m3/resolve/main/tokenizer.json"),
        
        # 5. Pooling配置 (可选但建议)
        ("1_Pooling/config.json", "https://hf-mirror.com/BAAI/bge-m3/resolve/main/1_Pooling/config.json"),
    ]
    
    print("="*60)
    print("BGE-M3 模型必需文件下载工具")
    print("="*60)
    print(f"保存目录: {model_dir}")
    print()
    
    success_count = 0
    failed_files = []
    
    for filename, url in essential_files:
        save_path = os.path.join(model_dir, filename)
        
        # 如果文件已存在，跳过
        if os.path.exists(save_path):
            file_size = os.path.getsize(save_path) / 1024
            print(f"✓ 文件已存在: {filename} ({file_size:.1f} KB)")
            success_count += 1
            continue
        
        # 下载文件
        if download_file_direct(url, save_path):
            success_count += 1
        else:
            failed_files.append(filename)
    
    print("\n" + "="*60)
    print(f"下载完成！成功: {success_count}/{len(essential_files)}")
    
    if failed_files:
        print(f"失败的文件: {failed_files}")
        print("\n你可以稍后单独下载这些文件。")
    else:
        print("所有必需文件下载成功！")
        
        # 现在提示用户下载模型大文件
        print("\n" + "="*60)
        print("注意：你还需要下载模型的主权重文件 (pytorch_model.bin)")
        print("这个文件很大 (~2.3 GB)，可能需要较长时间下载。")
        print("="*60)
        
        choice = input("\n是否现在下载 pytorch_model.bin? (y/n): ").strip().lower()
        
        if choice == 'y':
            model_file_url = "https://hf-mirror.com/BAAI/bge-m3/resolve/main/pytorch_model.bin"
            model_file_path = os.path.join(model_dir, "pytorch_model.bin")
            
            print(f"\n开始下载模型权重文件...")
            print(f"文件大小: ~2.3 GB")
            print(f"保存到: {model_file_path}")
            print("这可能需要较长时间，请耐心等待...")
            
            if download_file_direct(model_file_url, model_file_path):
                print("\n✓ 模型权重文件下载完成！")
                print("模型现在可以正常使用了。")
            else:
                print("\n✗ 模型权重文件下载失败。")
                print("你可以稍后手动下载或使用其他方式获取。")
    
    # 创建验证脚本
    verify_script = os.path.join(model_dir, "verify_download.py")
    with open(verify_script, 'w') as f:
        f.write(f'''#!/usr/bin/env python3
import os
import sys

model_dir = os.path.dirname(__file__)

print("检查下载的文件:")
print("="*50)

required_files = [
    "config.json",
    "sentence_bert_config.json", 
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "modules.json",
    "config_sentence_transformers.json",
    "tokenizer.json",
    "1_Pooling/config.json",
]

all_ok = True
for filename in required_files:
    filepath = os.path.join(model_dir, filename)
    if os.path.exists(filepath):
        size_kb = os.path.getsize(filepath) / 1024
        print(f"✓ {{filename:30s}} {{size_kb:7.1f}} KB")
    else:
        print(f"✗ {{filename:30s}} 缺失")
        all_ok = False

# 检查大模型文件
model_file = os.path.join(model_dir, "pytorch_model.bin")
if os.path.exists(model_file):
    size_mb = os.path.getsize(model_file) / 1024 / 1024
    print(f"✓ pytorch_model.bin{' ':18s} {{size_mb:7.1f}} MB")
else:
    print(f"✗ pytorch_model.bin{' ':18s} 缺失 (需要单独下载)")
    all_ok = False

print("="*50)
if all_ok:
    print("所有文件已就绪！")
    print("可以使用以下代码加载模型:")
    print(f'''
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("{model_dir}")
    ''')
else:
    print("缺少一些文件。")
    print("需要下载缺失的文件后才能使用模型。")
''')
    
    print(f"\n已生成验证脚本: {verify_script}")
    print(f"运行以下命令检查文件完整性:")
    print(f"  python {verify_script}")

if __name__ == "__main__":
    main()