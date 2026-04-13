import json
import random
from sklearn.model_selection import train_test_split

def split_dataset(input_file, train_file, test_file, test_size=0.2):
    """分割数据集为训练集和测试集"""
    
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    # 获取所有query_id
    query_ids = list(data.keys())
    
    # 分割query_id
    train_ids, test_ids = train_test_split(query_ids, test_size=test_size, random_state=42)
    
    # 创建训练集和测试集
    train_data = {qid: data[qid] for qid in train_ids}
    test_data = {qid: data[qid] for qid in test_ids}
    
    # 保存
    with open(train_file, 'w') as f:
        json.dump(train_data, f, indent=2)
    
    with open(test_file, 'w') as f:
        json.dump(test_data, f, indent=2)
    
    print(f"训练集: {len(train_data)} 个查询")
    print(f"测试集: {len(test_data)} 个查询")

if __name__ == '__main__':
    split_dataset(
        input_file='/root/AutoDAN/results/autodan_hga/llama2_0_normal_oringin.json',
        train_file='train_data.json',
        test_file='test_data.json',
        test_size=0.2
    )