import json
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, classification_report, f1_score, matthews_corrcoef, precision_score, recall_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from LLM4Intent.tools.annotated import get_transaction, get_transaction_receipt, get_transaction_trace

intent_cat = json.load(open("intent_cat.json"))
all_intents = []
for l1 in intent_cat:
    if "subcategories" in l1:
        for l2 in l1["subcategories"]:
            if "behaviors" in l2:
                for l3 in l2["behaviors"]:
                    all_intents.append(l3["id"])  # keep L3 id only

intent_map = {intent: i for i, intent in enumerate(all_intents)}
print(intent_map)

def get_tx_feature(tx_hash) -> dict:
    basic_transaction_info = get_transaction(tx_hash)  # a json
    receipt = get_transaction_receipt(tx_hash)  # a json
    trace = get_transaction_trace(tx_hash)  # a json

    # print(basic_transaction_info)
    # print(receipt)

    nonce = basic_transaction_info["nonce"]
    gasPrice = basic_transaction_info["gasPrice"]
    gas = basic_transaction_info["gas"]
    value = basic_transaction_info["value"]
    inputLength = len(basic_transaction_info["input"])
    blockNumber = basic_transaction_info["blockNumber"]
    transactionIndex = basic_transaction_info["transactionIndex"]

    # cumulativeGasUsed = receipt["cumulativeGasUsed"]
    logLength = len(receipt["logs"])
    gasUsed = receipt["gasUsed"]

    traceLength = len(trace)

    return [
        nonce,
        gasPrice,
        gas,
        value,
        inputLength,
        blockNumber,
        transactionIndex,
        logLength,
        gasUsed,
        traceLength,
    ]


labelled_txs = json.load(open("labelled_txs.json"))

tx_features = []
tx_intents = []
for labelled_tx in labelled_txs:
    tx_feature = get_tx_feature(labelled_tx["Tx"])
    tx_features.append(tx_feature)
    labels = labelled_tx["Intent Category L3"]
    # convert labels to integers
    intents = []
    for label in labels:
        # extract the intent category from the label
        label = label.split(" ")[0].strip()
        intent = intent_map.get(label)
        if intent is not None:
            intents.append(intent)
        else:
            print(f"Warning: Unknown intent {label}")

    tx_intents.append(intents)

X = np.array(tx_features)

# Use MultiLabelBinarizer to convert lists of intents to binary matrix
mlb = MultiLabelBinarizer()
y = mlb.fit_transform(tx_intents)

# Check class distribution for each output
print("Class distribution for each intent:")
for i, intent_name in enumerate(mlb.classes_):
    unique, counts = np.unique(y[:, i], return_counts=True)
    class_dist = dict(zip(unique, counts))
    print(f"Intent {i} ({intent_name}): {class_dist}")

# normalize the features column by column
X = (X - np.mean(X, axis=0)) / np.std(X, axis=0)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Replace LogisticRegression with a model that can handle single-class data
from sklearn.ensemble import RandomForestClassifier
# Use MultiOutputClassifier for multi-label classification
base_model = RandomForestClassifier(n_estimators=100, random_state=42)
model = MultiOutputClassifier(base_model)

# Alternative approach using dummy classifier for columns with only one class
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin

class MultiLabelClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self):
        self.classifiers = []
        
    def fit(self, X, y):
        self.n_labels = y.shape[1]
        self.classifiers = []
        
        for i in range(self.n_labels):
            # Check if column has only one class
            if len(np.unique(y[:, i])) == 1:
                clf = DummyClassifier(strategy="constant", constant=np.unique(y[:, i])[0])
            else:
                clf = RandomForestClassifier(n_estimators=100, random_state=42)
            clf.fit(X, y[:, i])
            self.classifiers.append(clf)
        return self
        
    def predict(self, X):
        y_pred = np.zeros((X.shape[0], self.n_labels))
        for i, clf in enumerate(self.classifiers):
            y_pred[:, i] = clf.predict(X)
        return y_pred

# Comment out the previous model and use our custom classifier
# model = MultiOutputClassifier(base_model)
model = MultiLabelClassifier()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# 计算并打印准确率
accuracy = accuracy_score(y_test, y_pred)
print(f'准确率: {accuracy:.2f}')

recall = recall_score(y_test, y_pred, average='micro')
print(f'召回率: {recall:.2f}')

precision = precision_score(y_test, y_pred, average='micro')
print(f'精确度: {precision:.2f}')

f1 = f1_score(y_test, y_pred, average='micro')
print(f'F1_micro分数: {f1:.2f}')


cohen_kappa = cohen_kappa_score(y_test, y_pred)
print(f'Cohen Kappa: {cohen_kappa:.2f}')

mcc = matthews_corrcoef(y_test, y_pred)
print(f'MCC: {mcc:.2f}')


# 为多标签分类计算混淆矩阵
def multilabel_confusion_matrix_summary(y_true, y_pred):
    """
    Calculate multilabel confusion matrix and summarize results.
    
    For multi-label classification, we compute:
    - Total TP, FP, TN, FN across all labels
    - Per-label confusion matrices
    
    Returns aggregate confusion statistics and per-label confusion matrices
    """
    # Get number of labels
    n_labels = y_true.shape[1]
    
    # Initialize counters
    total_tp = 0
    total_fp = 0
    total_tn = 0
    total_fn = 0
    
    # Store per-label confusion matrices
    label_cms = []
    
    print(f"\n混淆矩阵统计 (共 {n_labels} 个标签):")
    print("标签\t\tTP\tFP\tTN\tFN\t精确度\t召回率\tF1")
    print("-" * 70)
    
    for i in range(n_labels):
        # Extract column for current label
        true_label = y_true[:, i]
        pred_label = y_pred[:, i]
        
        # Calculate confusion matrix elements
        tp = np.sum((true_label == 1) & (pred_label == 1))
        fp = np.sum((true_label == 0) & (pred_label == 1))
        tn = np.sum((true_label == 0) & (pred_label == 0))
        fn = np.sum((true_label == 1) & (pred_label == 0))
        
        # Accumulate totals
        total_tp += tp
        total_fp += fp
        total_tn += tn
        total_fn += fn
        
        # Calculate metrics
        precision_i = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall_i = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_i = 2 * precision_i * recall_i / (precision_i + recall_i) if (precision_i + recall_i) > 0 else 0
        
        # Print per-label results
        print(f"标签 {i}\t\t{tp}\t{fp}\t{tn}\t{fn}\t{precision_i:.2f}\t{recall_i:.2f}\t{f1_i:.2f}")
        
        # Store per-label confusion matrix
        label_cm = np.array([[tn, fp], [fn, tp]])
        label_cms.append(label_cm)
    
    # Calculate overall metrics
    total_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    total_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    total_f1 = 2 * total_precision * total_recall / (total_precision + total_recall) if (total_precision + total_recall) > 0 else 0
    
    print("-" * 70)
    print(f"总计\t\t{total_tp}\t{total_fp}\t{total_tn}\t{total_fn}\t{total_precision:.2f}\t{total_recall:.2f}\t{total_f1:.2f}")
    
    return {
        'total_tp': total_tp,
        'total_fp': total_fp,
        'total_tn': total_tn,
        'total_fn': total_fn,
        'precision': total_precision,
        'recall': total_recall,
        'f1': total_f1,
        'per_label_confusion_matrices': label_cms
    }

# 打印混淆矩阵
print('\n多标签分类混淆矩阵:')
multi_cm_results = multilabel_confusion_matrix_summary(y_test, y_pred)

# Replace the old confusion matrix calculation with a call to sklearn's multilabel_confusion_matrix
from sklearn.metrics import multilabel_confusion_matrix
ml_cm = multilabel_confusion_matrix(y_test, y_pred)
print("\n每个标签的混淆矩阵 (使用sklearn.metrics.multilabel_confusion_matrix):")
for i, cm in enumerate(ml_cm):
    print(f"标签 {i}:")
    print(cm)

# 打印分类报告
# 包括每个类别的精确度、召回率和F1分数
print('\n分类报告:')
print(classification_report(y_test, y_pred))