from transformers import RobertaForSequenceClassification, RobertaTokenizer

# 自动加载 .safetensors 文件
model = RobertaForSequenceClassification.from_pretrained('/root/autodl-tmp/predictor/')
tokenizer = RobertaTokenizer.from_pretrained('/root/autodl-tmp/predictor/')