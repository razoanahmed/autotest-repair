#!/usr/bin/env bash
# Set up the project: authors' code, models and Python environment.
# Tested on Ubuntu 22.04 (arm64) with Python 3.10.
set -e
cd "$(dirname "$0")"

# 1. Authors' Auto-Test code, pinned to the commit used in this project
if [ ! -d autotest_original ]; then
  git clone https://github.com/qixuchen/AutoTest.git autotest_original
  git -C autotest_original checkout 4acf65c
fi

# 2. Python environment
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# 3. Models (about 2 GB in total)
mkdir -p models/GLoVe models/all-MiniLM-L6-v2/1_Pooling models/bert-base-uncased
if [ ! -f models/GLoVe/glove.6B.50d.txt ]; then
  curl -L -o models/glove.6B.zip https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip
  unzip -j models/glove.6B.zip glove.6B.50d.txt -d models/GLoVe
  rm models/glove.6B.zip
fi
HF=https://huggingface.co
for f in config.json modules.json sentence_bert_config.json config_sentence_transformers.json \
         tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors \
         1_Pooling/config.json; do
  [ -f "models/all-MiniLM-L6-v2/$f" ] || curl -L -o "models/all-MiniLM-L6-v2/$f" \
    "$HF/sentence-transformers/all-MiniLM-L6-v2/resolve/main/$f"
done
for f in config.json vocab.txt tokenizer_config.json tokenizer.json; do
  [ -f "models/bert-base-uncased/$f" ] || curl -L -o "models/bert-base-uncased/$f" \
    "$HF/bert-base-uncased/resolve/main/$f"
done
DODUO=autotest_original/code/AutoTest/doduo-project/model
if [ ! -f "$DODUO/sato0_mosato_bert_bert-base-uncased-bs16-ml-32__sato0-1.00_best_micro_f1.pt" ]; then
  mkdir -p "$DODUO"
  curl -L -o models/doduo_model.tar.gz https://doduo-data.s3-us-west-2.amazonaws.com/model.tar.gz
  tar -xzf models/doduo_model.tar.gz -C "$(dirname "$DODUO")" \
    "model/sato0_mosato_bert_bert-base-uncased-bs16-ml-32__sato0-1.00_best_micro_f1.pt"
  rm models/doduo_model.tar.gz
fi
echo "Setup finished."
