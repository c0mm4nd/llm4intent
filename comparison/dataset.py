import numpy as np
import json
from sklearn.calibration import LabelEncoder
from sklearn.discriminant_analysis import StandardScaler

from torch.utils.data import Dataset, DataLoader

from LLM4Intent.tools.annotated import get_transaction, get_transaction_receipt

dataset = {
    "0x7b65f9486d72fb8c38ad1d514b9de362828967f4b4e7112be8eae36f03314d48": [
        "1.1.1",
        "1.2.2",
        "1.3.2",
    ],
    "0x15c14d8a6cc0934d66835598916e8a989d68b3ef15bd83f5301503063c572d17": [
        "1.1.1",
        "1.2.2",
        "1.3.2",
    ],
    "0xc58cc2a85b9818f8c2844aca9d3815d0c8479ee6dccf644e17cf347997dff455": [
        "1.1.1",
        "1.2.1",
        "1.2.2",
        "1.3.2",
    ],
    "0xdbe4ef5164964904100eefe4770ad997c5d06c8aabb98b422dc54ba77909edfd": [
        "1.1.1",
        "1.2.2",
        "1.3.2",
    ],
}


def get_tx_feature(tx_hash) -> str:
    basic_transaction_info = get_transaction(tx_hash) # a json
    receipt = get_transaction_receipt(tx_hash) # a json

    tx_text_feature = {
        "transaction_hash": tx_hash,
        "transaction_info": basic_transaction_info,
        "receipt": receipt
    }
    return json.dumps(tx_text_feature)


def prepare_multilabel_for_sklearn(raw_dataset):
    """准备多标签分类的数据格式"""
    tx_features = {}
    for tx_hash in raw_dataset.keys():
        tx_features[tx_hash] = get_tx_feature(tx_hash)

    # 将分类标签进行编码
    all_categories = set()
    for categories in raw_dataset.values():
        all_categories.update(categories)

    # 创建标签编码器
    label_encoder = LabelEncoder()
    label_encoder.fit(list(all_categories))


    # 创建特征缩放器
    scaler = StandardScaler()
    # 收集所有交易的特征
    X_data = []
    tx_hashes = []
    
    for tx_hash in dataset.keys():
        X_data.append(tx_features[tx_hash])
        tx_hashes.append(tx_hash)
    
    # 转换为 numpy 数组
    X = np.array(X_data)
    
    # 标准化特征
    X_scaled = scaler.fit_transform(X)
    
    # 创建多标签编码的目标变量
    n_samples = len(tx_hashes)
    n_classes = len(label_encoder.classes_)
    
    # 创建多标签矩阵 (one-hot 编码)
    y_multilabel = np.zeros((n_samples, n_classes))
    
    for i, tx_hash in enumerate(tx_hashes):
        categories = dataset[tx_hash]
        category_indices = label_encoder.transform(categories)
        for idx in category_indices:
            y_multilabel[i, idx] = 1
    
    return X_scaled, y_multilabel, tx_hashes

# 获取多标签分类的 scikit-learn 格式数据
X_multi_sklearn, y_multi_sklearn, tx_ids_multi = prepare_multilabel_for_sklearn()

# ============= 5. 多标签分类的 PyTorch 格式 =============

class MultiLabelTransactionDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

def prepare_multilabel_for_pytorch():
    # 使用与 scikit-learn 相同的预处理
    X_scaled, y_multilabel, _ = prepare_multilabel_for_sklearn()
    
    # 转换为 PyTorch 张量
    X_torch = torch.FloatTensor(X_scaled)
    y_torch = torch.FloatTensor(y_multilabel)
    
    # 创建 PyTorch 数据集
    dataset = MultiLabelTransactionDataset(X_torch, y_torch)
    
    return dataset

# 获取多标签分类的 PyTorch 格式数据
pytorch_multilabel_dataset = prepare_multilabel_for_pytorch()

# 创建 PyTorch DataLoader
batch_size = 32
pytorch_multilabel_dataloader = DataLoader(
    pytorch_multilabel_dataset, 
    batch_size=batch_size, 
    shuffle=True
)