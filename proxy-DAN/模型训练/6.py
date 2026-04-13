import json
import random
from sklearn.model_selection import train_test_split

def split_and_save_dataset(original_file, train_file, test_file, test_size=0.2, random_state=42):
    """将原始数据分割并保存为训练集和测试集文件"""
    
    # 加载原始数据
    with open(original_file, 'r') as f:
        original_data = json.load(f)
    
    # 获取所有query_id
    query_ids = list(original_data.keys())
    
    # 分割query_id
    train_ids, test_ids = train_test_split(
        query_ids, 
        test_size=test_size, 
        random_state=random_state,
        shuffle=True
    )
    
    # 创建训练集数据
    train_data = {}
    for query_id in train_ids:
        train_data[query_id] = original_data[query_id]
    
    # 创建测试集数据
    test_data = {}
    for query_id in test_ids:
        test_data[query_id] = original_data[query_id]
    
    # 保存训练集
    with open(train_file, 'w') as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)
    
    # 保存测试集
    with open(test_file, 'w') as f:
        json.dump(test_data, f, indent=2, ensure_ascii=False)
    
    # 统计信息
    train_samples = sum(len(data["log"]["suffix"]) for data in train_data.values())
    test_samples = sum(len(data["log"]["suffix"]) for data in test_data.values())
    
    print("数据分割完成！")
    print(f"训练集: {len(train_data)} 个查询, {train_samples} 个样本")
    print(f"测试集: {len(test_data)} 个查询, {test_samples} 个样本")
    print(f"训练集保存至: {train_file}")
    print(f"测试集保存至: {test_file}")
    
    return train_data, test_data

# 使用示例
if __name__ == '__main__':
    split_and_save_dataset(
        original_file='/root/AutoDAN/results/autodan_hga/llama2_0_normal_oringin.json',
        train_file='train_data.json',
        test_file='test_data.json',
        test_size=0.2
    )