# download_missing_files.sh
#!/bin/bash

# 进入模型目录
cd ~/faiss2/bge-m3-essential

# 从HuggingFace下载缺失的分词器文件
wget https://huggingface.co/BAAI/bge-m3/resolve/main/sentencepiece.bpe.model
wget https://huggingface.co/BAAI/bge-m3/resolve/main/tokenizer.json
wget https://huggingface.co/BAAI/bge-m3/resolve/main/tokenizer_config.json

# 如果需要，还可以下载其他配置文件
wget https://huggingface.co/BAAI/bge-m3/resolve/main/config.json
wget https://huggingface.co/BAAI/bge-m3/resolve/main/generation_config.json