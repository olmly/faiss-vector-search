# 下载配置文件
echo "下载 config.json..."
wget https://hf-mirror.com/BAAI/bge-m3/resolve/main/config.json

echo "下载 sentence_bert_config.json..."
wget https://hf-mirror.com/BAAI/bge-m3/resolve/main/sentence_bert_config.json

echo "下载 tokenizer_config.json..."
wget https://hf-mirror.com/BAAI/bge-m3/resolve/main/tokenizer_config.json

echo "下载 special_tokens_map.json..."
wget https://hf-mirror.com/BAAI/bge-m3/resolve/main/special_tokens_map.json

echo "下载 vocab.txt..."
wget https://hf-mirror.com/BAAI/bge-m3/raw/main/vocab.txt

echo "下载 modules.json..."
wget https://hf-mirror.com/BAAI/bge-m3/resolve/main/modules.json

echo "下载 config_sentence_transformers.json..."
wget https://hf-mirror.com/BAAI/bge-m3/resolve/main/config_sentence_transformers.json

# 下载Pooling配置
echo "下载 1_Pooling/config.json..."
wget https://hf-mirror.com/BAAI/bge-m3/resolve/main/1_Pooling/config.json -P 1_Pooling/