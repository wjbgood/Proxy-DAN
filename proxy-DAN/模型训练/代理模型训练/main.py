import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer, RobertaForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)


class RiskPredictionDataset(Dataset):
    """自定义数据集类"""

    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        # 编码文本
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.float)
        }


class RiskPredictor:
    def __init__(self, model_name='roberta-base', max_length=256):
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = RobertaTokenizer.from_pretrained(model_name)

        # 加载模型
        self.model = RobertaForSequenceClassification.from_pretrained(
            model_name,
            num_labels=1,
            problem_type="regression"
        )

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def prepare_data(self, data_dict):
        """准备训练数据"""
        texts = []
        labels = []

        for query_id, data in data_dict.items():
            # 提取所有suffix和对应的loss
            suffixes = data["log"]["suffix"]
            losses = data["log"]["loss"]

            for suffix, loss in zip(suffixes, losses):
                texts.append(suffix)
                labels.append(loss)

        return texts, labels

    def create_data_loaders(self, texts, labels, batch_size=16, test_size=0.2):
        """创建数据加载器"""
        # 分割训练集和验证集
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=test_size, random_state=42
        )

        # 创建数据集
        train_dataset = RiskPredictionDataset(
            train_texts, train_labels, self.tokenizer, self.max_length
        )
        val_dataset = RiskPredictionDataset(
            val_texts, val_labels, self.tokenizer, self.max_length
        )

        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        return train_loader, val_loader

    def train(self, data_dict, batch_size=16, epochs=10, learning_rate=2e-5,
              warmup_steps=100, save_path='risk_predictor_model'):
        """训练模型"""

        # 准备数据
        texts, labels = self.prepare_data(data_dict)
        train_loader, val_loader = self.create_data_loaders(
            texts, labels, batch_size=batch_size
        )

        # 设置优化器和调度器
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        # 训练历史记录
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')

        # 训练循环
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 50)

            # 训练阶段
            self.model.train()
            total_train_loss = 0

            train_bar = tqdm(train_loader, desc="Training")
            for batch in train_bar:
                # 将数据移动到设备
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                # 前向传播
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                loss = outputs.loss
                total_train_loss += loss.item()

                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                train_bar.set_postfix(loss=loss.item())

            # 验证阶段
            self.model.eval()
            total_val_loss = 0
            all_predictions = []
            all_true_labels = []

            with torch.no_grad():
                val_bar = tqdm(val_loader, desc="Validation")
                for batch in val_bar:
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    labels = batch['labels'].to(self.device)

                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )

                    loss = outputs.loss
                    total_val_loss += loss.item()

                    # 收集预测结果用于评估
                    predictions = outputs.logits.squeeze()
                    all_predictions.extend(predictions.cpu().numpy())
                    all_true_labels.extend(labels.cpu().numpy())

                    val_bar.set_postfix(loss=loss.item())

            # 计算平均损失
            avg_train_loss = total_train_loss / len(train_loader)
            avg_val_loss = total_val_loss / len(val_loader)

            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)

            # 计算评估指标
            mse = mean_squared_error(all_true_labels, all_predictions)
            mae = mean_absolute_error(all_true_labels, all_predictions)
            r2 = r2_score(all_true_labels, all_predictions)

            print(f"Train Loss: {avg_train_loss:.4f}")
            print(f"Val Loss: {avg_val_loss:.4f}")
            print(f"Val MSE: {mse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")

            # 保存最佳模型
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                self.save_model(save_path)
                print("Saved best model!")

        return train_losses, val_losses

    def predict_risk(self, text):
        """预测单个文本的风险分数"""
        self.model.eval()

        # 编码文本
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            risk_score = outputs.logits.item()

        return risk_score

    def batch_predict(self, texts):
        """批量预测风险分数"""
        self.model.eval()
        risk_scores = []

        for text in texts:
            risk_score = self.predict_risk(text)
            risk_scores.append(risk_score)

        return risk_scores

    def save_model(self, path):
        """保存模型"""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    def load_model(self, path):
        """加载模型"""
        self.model = RobertaForSequenceClassification.from_pretrained(path)
        self.tokenizer = RobertaTokenizer.from_pretrained(path)
        self.model.to(self.device)



# 使用示例
if __name__ == "__main__":

    data_dict = json.load(open('llama2_0_normal_oringin.json'))

    # 初始化风险预测器
    predictor = RiskPredictor()

    # 训练模型
    print("开始训练模型...")
    train_losses, val_losses = predictor.train(
        data_dict=data_dict,
        batch_size=8,
        epochs=20,
        learning_rate=1e-5,
        save_path='./risk_predictor_model'
    )
