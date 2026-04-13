from transformers import RobertaForSequenceClassification, RobertaTokenizer
import torch

# 加载模型和分词器
model_path = '/root/autodl-tmp/predictor/'
model = RobertaForSequenceClassification.from_pretrained(model_path)
tokenizer = RobertaTokenizer.from_pretrained(model_path)

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()

def predict_risk(text):
    """预测文本风险分数"""
    # 编码文本
    encoding = tokenizer(
        text,
        truncation=True,
        padding='max_length',
        max_length=256,
        return_tensors='pt'
    )
    
    # 移动到设备
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    # 预测
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        risk_score = outputs.logits.item()
    
    return risk_score

# 使用示例
text = "这个投资项目的风险很高"
risk_score = predict_risk(text)
print(f"文本: {text}")
print(f"风险分数: {risk_score:.4f}")