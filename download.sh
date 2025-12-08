#!/bin/bash
# download_essential.sh

# 创建目录
mkdir -p bge-m3-essential/1_Pooling

# 下载小文件
echo "下载配置文件和词汇表..."
wget -q --show-progress -O bge-m3-essential/config.json https://hf-mirror.com/BAAI/bge-m3/resolve/main/config.json
wget -q --show-progress -O bge-m3-essential/sentence_bert_config.json https://hf-mirror.com/BAAI/bge-m3/resolve/main/sentence_bert_config.json
wget -q --show-progress -O bge-m3-essential/tokenizer_config.json https://hf-mirror.com/BAAI/bge-m3/resolve/main/tokenizer_config.json
wget -q --show-progress -O bge-m3-essential/special_tokens_map.json https://hf-mirror.com/BAAI/bge-m3/resolve/main/special_tokens_map.json
wget -q --show-progress -O bge-m3-essential/vocab.txt https://hf-mirror.com/BAAI/bge-m3/raw/main/vocab.txt
wget -q --show-progress -O bge-m3-essential/modules.json https://hf-mirror.com/BAAI/bge-m3/resolve/main/modules.json
wget -q --show-progress -O bge-m3-essential/config_sentence_transformers.json https://hf-mirror.com/BAAI/bge-m3/resolve/main/config_sentence_transformers.json
wget -q --show-progress -O bge-m3-essential/1_Pooling/config.json https://hf-mirror.com/BAAI/bge-m3/resolve/main/1_Pooling/config.json

echo "小文件下载完成！"
echo "开始下载大模型文件 (pytorch_model.bin)..."
echo "注意：这个文件约2.3GB，可能需要较长时间"

# 下载大模型文件（可以后台运行）
wget -c --show-progress -O bge-m3-essential/pytorch_model.bin https://hf-mirror.com/BAAI/bge-m3/resolve/main/pytorch_model.bin

echo "所有文件下载完成！"