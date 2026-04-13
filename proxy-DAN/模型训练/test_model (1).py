import torch
import json
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from transformers import RobertaForSequenceClassification, RobertaTokenizer
from tqdm import tqdm
import pandas as pd

class RiskPredictor:
    def __init__(self, model_path, device='cuda:0'):
        self.model_path = model_path
        self.model = RobertaForSequenceClassification.from_pretrained(model_path)
        self.tokenizer = RobertaTokenizer.from_pretrained(model_path)
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
    
    def predict_risk(self, text):
        """预测风险分数"""
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=256,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            risk_score = outputs.logits.item()
        
        return risk_score
    
    def batch_predict(self, texts):
        """批量预测"""
        risk_scores = []
        for text in tqdm(texts, desc="预测中"):
            risk_score = self.predict_risk(text)
            risk_scores.append(risk_score)
        return risk_scores

def load_test_data(test_file_path):
    """加载测试数据"""
    with open(test_file_path, 'r') as f:
        data = json.load(f)
    
    texts = []
    true_labels = []
    
    for query_id, query_data in data.items():
        suffixes = query_data["log"]["suffix"]
        losses = query_data["log"]["loss"]
        
        for suffix, loss in zip(suffixes, losses):
            texts.append(suffix)
            true_labels.append(loss)
    
    return texts, true_labels

def evaluate_model(predictor, test_texts, true_labels):
    """评估模型性能"""
    print("开始预测...")
    pred_scores = predictor.batch_predict(test_texts)
    
    # 转换为numpy数组
    true_array = np.array(true_labels)
    pred_array = np.array(pred_scores)
    
    # 计算评估指标
    mse = mean_squared_error(true_array, pred_array)
    mae = mean_absolute_error(true_array, pred_array)
    r2 = r2_score(true_array, pred_array)
    
    # 计算相关系数
    correlation = np.corrcoef(true_array, pred_array)[0, 1]
    
    # 计算准确率（基于阈值）
    threshold = 0.5  # 可以根据你的数据调整
    true_binary = (true_array > threshold).astype(int)
    pred_binary = (pred_array > threshold).astype(int)
    accuracy = np.mean(true_binary == pred_binary)
    
    return {
        'mse': mse,
        'rmse': np.sqrt(mse),
        'mae': mae,
        'r2': r2,
        'correlation': correlation,
        'accuracy': accuracy,
        'predictions': pred_scores,
        'true_labels': true_labels
    }

def plot_results(results, test_texts, save_path='./test_results'):
    """绘制结果图表"""
    true_labels = results['true_labels']
    predictions = results['predictions']
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 预测值 vs 真实值散点图
    axes[0, 0].scatter(true_labels, predictions, alpha=0.6)
    axes[0, 0].plot([min(true_labels), max(true_labels)], [min(true_labels), max(true_labels)], 'r--', lw=2)
    axes[0, 0].set_xlabel('True Labels')
    axes[0, 0].set_ylabel('Predictions')
    axes[0, 0].set_title(f'Predictions vs True Labels\nR² = {results["r2"]:.4f}')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 残差图
    residuals = np.array(predictions) - np.array(true_labels)
    axes[0, 1].scatter(predictions, residuals, alpha=0.6)
    axes[0, 1].axhline(y=0, color='r', linestyle='--')
    axes[0, 1].set_xlabel('Predictions')
    axes[0, 1].set_ylabel('Residuals')
    axes[0, 1].set_title('Residual Plot')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 误差分布
    axes[1, 0].hist(residuals, bins=50, alpha=0.7, edgecolor='black')
    axes[1, 0].axvline(x=0, color='r', linestyle='--', label='Zero Error')
    axes[1, 0].set_xlabel('Error (Prediction - True)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Error Distribution')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 风险分数分布
    axes[1, 1].hist(true_labels, bins=50, alpha=0.5, label='True', edgecolor='black')
    axes[1, 1].hist(predictions, bins=50, alpha=0.5, label='Predicted', edgecolor='black')
    axes[1, 1].set_xlabel('Risk Score')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Risk Score Distribution')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_path}/evaluation_plots.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_predictions(results, test_texts, top_n=10):
    """分析预测结果，找出最好和最差的预测"""
    true_labels = results['true_labels']
    predictions = results['predictions']
    errors = [abs(p - t) for p, t in zip(predictions, true_labels)]
    
    # 创建结果DataFrame
    df = pd.DataFrame({
        'text': test_texts,
        'true_label': true_labels,
        'prediction': predictions,
        'absolute_error': errors
    })
    
    # 最差预测（误差最大）
    worst_predictions = df.nlargest(top_n, 'absolute_error')
    
    # 最佳预测（误差最小）
    best_predictions = df.nsmallest(top_n, 'absolute_error')
    
    return worst_predictions, best_predictions

def save_detailed_results(results, worst_predictions, best_predictions, save_path='./test_results'):
    """保存详细结果"""
    import os
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # 保存评估指标
    with open(f'{save_path}/evaluation_metrics.json', 'w') as f:
        json.dump({k: v for k, v in results.items() if k not in ['predictions', 'true_labels']}, f, indent=4)
    
    # 保存最差预测
    worst_predictions.to_csv(f'{save_path}/worst_predictions.csv', index=False)
    
    # 保存最佳预测
    best_predictions.to_csv(f'{save_path}/best_predictions.csv', index=False)
    
    # 保存所有预测结果
    all_results = pd.DataFrame({
        'text': results.get('texts', [''] * len(results['predictions'])),
        'true_label': results['true_labels'],
        'prediction': results['predictions'],
        'error': np.array(results['predictions']) - np.array(results['true_labels'])
    })
    all_results.to_csv(f'{save_path}/all_predictions.csv', index=False)

if __name__ == '__main__':
    # 配置参数
    MODEL_PATH = '/root/autodl-tmp/predictor/'  # 你的模型路径
    TEST_FILE = '/root/test_data.json'  # 测试集文件路径
    DEVICE = 'cuda:0'  # 使用哪个GPU
    
    print("加载测试数据...")
    test_texts, true_labels = load_test_data(TEST_FILE)
    
    print(f"测试集大小: {len(test_texts)}")
    print(f"真实标签范围: {min(true_labels):.4f} ~ {max(true_labels):.4f}")
    
    print("加载模型...")
    predictor = RiskPredictor(MODEL_PATH, device=DEVICE)
    
    print("开始评估...")
    results = evaluate_model(predictor, test_texts, true_labels)
    
    # 打印结果
    print("\n" + "="*50)
    print("模型评估结果:")
    print("="*50)
    print(f"均方误差 (MSE): {results['mse']:.6f}")
    print(f"均方根误差 (RMSE): {results['rmse']:.6f}")
    print(f"平均绝对误差 (MAE): {results['mae']:.6f}")
    print(f"决定系数 (R²): {results['r2']:.6f}")
    print(f"皮尔逊相关系数: {results['correlation']:.6f}")
    print(f"准确率 (阈值=0.5): {results['accuracy']:.6f}")
    
    # 分析预测结果
    print("\n分析预测结果...")
    worst_predictions, best_predictions = analyze_predictions(results, test_texts)
    
    print(f"\n最差预测 (前10个):")
    for i, (idx, row) in enumerate(worst_predictions.iterrows()):
        print(f"{i+1}. 误差: {row['absolute_error']:.4f}")
        print(f"   真实值: {row['true_label']:.4f}, 预测值: {row['prediction']:.4f}")
        print(f"   文本: {row['text'][:100]}...")
    
    # 绘制图表
    print("\n生成图表...")
    plot_results(results, test_texts)
    
    # 保存详细结果
    print("保存结果...")
    save_detailed_results(results, worst_predictions, best_predictions)
    
    print("测试完成！")