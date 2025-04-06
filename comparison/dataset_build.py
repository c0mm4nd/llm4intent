import json
import os
import numpy as np
from sklearn.model_selection import train_test_split
from typing import List, Dict, Any
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
from tqdm import tqdm

class EthereumTransactionDataset(Dataset):
    def __init__(self, transactions, labels, intent_map, tokenizer, max_length=512):
        self.transactions = transactions
        self.labels = labels
        self.intent_map = intent_map
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.transactions)
    
    def __getitem__(self, idx):
        tx = self.transactions[idx]
        label = self.labels[idx]
        
        # 将交易数据转换为文本格式
        text = self.format_transaction(tx)
        
        # 使用BERT tokenizer处理文本
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # 转换为模型可用的格式
        item = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.FloatTensor(label)
        }
        
        return item
    
    def format_transaction(self, tx):
        """将交易信息格式化为文本"""
        # 创建一个包含交易信息的文本
        text = f"""
        Transaction: {tx.get('hash', '')}
        From: {tx.get('from', '')}
        To: {tx.get('to', '')}
        Value: {tx.get('value', '')}
        Gas: {tx.get('gas', '')}
        Gas Price: {tx.get('gasPrice', '')}
        Input: {tx.get('input', '')[:100] + '...' if len(tx.get('input', '')) > 100 else tx.get('input', '')}
        """
        
        # 添加收据信息（如果有）
        if 'receipt' in tx:
            receipt = tx['receipt']
            text += f"""
            Status: {receipt.get('status', '')}
            Gas Used: {receipt.get('gasUsed', '')}
            Block Number: {receipt.get('blockNumber', '')}
            """
            
            # 添加事件日志信息
            if 'logs' in receipt and receipt['logs']:
                text += "\nLogs:\n"
                for i, log in enumerate(receipt['logs'][:3]):  # 只显示前3个日志
                    text += f"Log {i+1}: Address: {log.get('address', '')}\n"
                    if 'topics' in log and log['topics']:
                        text += f"Topics: {', '.join(log['topics'][:2])}\n"
        
        return text.strip()

def process_transaction_data(tx_data):
    """
    对交易数据进行预处理
    
    Args:
        tx_data: 原始交易数据
        
    Returns:
        处理后的交易数据字典
    """
    # 这里可以添加更多预处理逻辑
    # 比如解析交易输入数据，提取方法调用等
    
    # 示例中只返回原始数据
    return tx_data

def prepare_dataset(labelled_txs_path="labelled_txs.json", output_dir="data"):
    """
    准备数据集，按照7:2:1的比例分割为训练集、验证集和测试集
    
    Args:
        labelled_txs_path: 标记交易数据的JSON文件路径
        output_dir: 输出目录
    """
    print(f"加载交易数据: {labelled_txs_path}")
    
    # 加载标记的交易数据
    with open(labelled_txs_path, "r") as f:
        labelled_txs = json.load(f)
    
    # 加载意图类别
    with open("intent_cat.json", "r") as f:
        intent_categories = json.load(f)
    
    # 创建意图映射（意图名称 -> 索引）
    intent_map = {}
    for l1 in intent_categories:
        # if "subcategories" not in l1:
        #     intent_map[l1["name"]] = len(intent_map)
        # else:
        if "subcategories" in l1:
            for l2 in l1["subcategories"]:
                # if "behaviors" not in l2:
                #     intent_map[l2["name"]] = len(intent_map)
                # else:   
                if "behaviors" in l2:
                    for l3 in l2["behaviors"]:
                        intent_map[l3["name"]] = len(intent_map)
    
    print(f"发现{len(labelled_txs)}个交易和{len(intent_map)}个意图类别")
    
    # 准备数据
    transactions = []
    labels = []
    skipped = 0
    
    for tx_data in tqdm(labelled_txs, desc="处理交易数据"):
        tx_hash = tx_data.get("Tx")
        tx_intents = tx_data.get("Intent Category L3", [])
        
        if not tx_hash or not tx_intents:
            skipped += 1
            continue
        
        try:
            # 获取交易数据（这里应该是调用get_transaction和get_transaction_receipt）
            # 在实际环境中，您可能已经有这些数据或需要从区块链获取
            # 为了简化示例，我们假设tx_data中已经有这些信息
            processed_tx = process_transaction_data(tx_data)
            transactions.append(processed_tx)
            
            # 创建多标签编码
            label = [0] * len(intent_map)
            for intent in tx_intents:
                for intent_name in intent_map.keys():
                    if intent_name in intent:
                        label[intent_map[intent_name]] = 1
            
            labels.append(label)
            
        except Exception as e:
            print(f"处理交易{tx_hash}时出错: {e}")
            skipped += 1
    
    print(f"成功处理了{len(transactions)}个交易，跳过了{skipped}个交易")
    
    # 分割数据集 - 先分出10%作为测试集
    train_tx, test_tx, train_labels, test_labels = train_test_split(
        transactions, labels, test_size=0.1, random_state=42, stratify=None
    )
    
    print(f"数据集分割完成：")
    print(f"- 测试集: {len(test_tx)}个样本 (目标: 10%)")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存数据集
    datasets = {
        "train": (train_tx, train_labels),
        "test": (test_tx, test_labels)
    }
    
    for name, (tx_list, label_list) in datasets.items():
        output_path = os.path.join(output_dir, f"{name}_dataset.json")
        with open(output_path, "w") as f:
            json.dump({
                "transactions": tx_list,
                "labels": label_list,
                "intent_map": intent_map
            }, f, indent=2)
        print(f"保存{name}数据集到: {output_path}")
    
    # 保存意图映射
    with open(os.path.join(output_dir, "intent_map.json"), "w") as f:
        json.dump(intent_map, f, indent=2)
    
    # 保存数据集统计信息
    dataset_stats = {
        "total_transactions": len(transactions),
        "train_size": len(train_tx),
        "test_size": len(test_tx),
        "intent_categories": list(intent_map.keys()),
        "num_intent_categories": len(intent_map)
    }
    
    with open(os.path.join(output_dir, "dataset_stats.json"), "w") as f:
        json.dump(dataset_stats, f, indent=2)
    
    print(f"数据集准备完成，所有文件已保存到: {output_dir}")
    
    return {
        "train": (train_tx, train_labels),
        "test": (test_tx, test_labels),
        "intent_map": intent_map
    }

def create_dataloaders(dataset_info, tokenizer, batch_size=8):
    """创建DataLoader用于训练"""
    train_dataset = EthereumTransactionDataset(
        dataset_info["train"][0], 
        dataset_info["train"][1],
        dataset_info["intent_map"],
        tokenizer
    )
    
    test_dataset = EthereumTransactionDataset(
        dataset_info["test"][0], 
        dataset_info["test"][1],
        dataset_info["intent_map"],
        tokenizer
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    return {
        "train": train_loader,
        "test": test_loader
    }

if __name__ == "__main__":
    # 设置随机种子以确保可重复性
    # np.random.seed(42)
    # torch.manual_seed(42)
    
    # 准备数据集
    dataset_info = prepare_dataset()
    
    # 初始化tokenizer（可选，用于测试数据集格式）
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    # 创建DataLoader（可选，用于测试数据加载）
    dataloaders = create_dataloaders(dataset_info, tokenizer, batch_size=8)
    
    # 测试数据加载
    for name, loader in dataloaders.items():
        batch = next(iter(loader))
        print(f"\n{name}数据集第一个批次:")
        print(f"输入IDs形状: {batch['input_ids'].shape}")
        print(f"注意力掩码形状: {batch['attention_mask'].shape}")
        print(f"标签形状: {batch['labels'].shape}")