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

# normalize the features column by column
X = (X - np.mean(X, axis=0)) / np.std(X, axis=0)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Import various models to try
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import RandomForestClassifier

# Choose one of these models by uncommenting the desired model:

# 1. Support Vector Machine (removed as default due to single-class issue)
# base_model = SVC(probability=True, random_state=42)

# 2. Gradient Boosting Classifier
# base_model = GradientBoostingClassifier(n_estimators=100, random_state=42)

# 3. Neural Network (Multi-layer Perceptron)
# base_model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=42)

# 4. K-Nearest Neighbors
# base_model = KNeighborsClassifier(n_neighbors=5)

# 5. Decision Tree
# base_model = DecisionTreeClassifier(random_state=42)

# 6. Naive Bayes
# base_model = GaussianNB()

# 7. AdaBoost
# base_model = AdaBoostClassifier(n_estimators=100, random_state=42)

# 8. Random Forest (currently being used in rf.py)
# base_model = RandomForestClassifier(n_estimators=100, random_state=42)

# 9. Original Logistic Regression (if you want to keep it)
base_model = LogisticRegression(solver="lbfgs", max_iter=1000)

# Alternative approach to handle single-class labels
from sklearn.dummy import DummyClassifier
from sklearn.base import BaseEstimator, ClassifierMixin

class MultiLabelClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, base_classifier=None):
        self.classifiers = []
        # Fixed initialization to avoid AttributeError
        self.base_classifier = base_classifier #if base_classifier is not None else LogisticRegression()
        
    def fit(self, X, y):
        self.n_labels = y.shape[1]
        self.classifiers = []
        
        for i in range(self.n_labels):
            # Check if column has only one class
            if len(np.unique(y[:, i])) == 1:
                clf = DummyClassifier(strategy="constant", constant=np.unique(y[:, i])[0])
                print(f"Using DummyClassifier for label {i} (only one class present)")
            else:
                # Create a clone of the base classifier to avoid shared state
                from sklearn.base import clone
                clf = clone(self.base_classifier)
            clf.fit(X, y[:, i])
            self.classifiers.append(clf)
        return self
        
    def predict(self, X):
        y_pred = np.zeros((X.shape[0], self.n_labels))
        for i, clf in enumerate(self.classifiers):
            y_pred[:, i] = clf.predict(X)
        return y_pred
    
    def predict_proba(self, X):
        """Return probability estimates for each label if base classifier supports it"""
        probas = []
        for i, clf in enumerate(self.classifiers):
            if hasattr(clf, 'predict_proba'):
                probas.append(clf.predict_proba(X))
            else:
                # For classifiers without predict_proba, create dummy probabilities
                pred = clf.predict(X)
                n_samples = X.shape[0]
                dummy_proba = np.zeros((n_samples, 2))
                for j in range(n_samples):
                    # Set probability to 1.0 for predicted class
                    dummy_proba[j, int(pred[j])] = 1.0
                probas.append(dummy_proba)
        return probas

# Use the custom classifier to handle the single-class issue
model = MultiLabelClassifier(base_classifier=base_model)

# Comment out the standard MultiOutputClassifier that doesn't handle single class
# model = MultiOutputClassifier(base_model)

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



# 打印混淆矩阵
# 混淆矩阵显示每个类别的预测情况
print('\n混淆矩阵:')
print(confusion_matrix(y_test, y_pred))

def calculate_metrics(confusion_matrix):
    """
    Calculate precision, recall, and f1 for each class from a confusion matrix.

    Parameters:
    confusion_matrix (np.ndarray): A square confusion matrix.

    Returns:
    dict: A dictionary containing precision, recall, and f1 for each class.
    """
    # 确保混淆矩阵是方阵
    if confusion_matrix.shape[0] != confusion_matrix.shape[1]:
        raise ValueError("Confusion matrix must be square.")

    num_classes = confusion_matrix.shape[0]
    metrics = {'precision': [], 'recall': [], 'f1': []}

    for i in range(num_classes):
        TP = confusion_matrix[i, i]  # True Positives
        FP = np.sum(confusion_matrix[:, i]) - TP  # False Positives
        FN = np.sum(confusion_matrix[i, :]) - TP  # False Negatives

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        metrics['precision'].append(precision)
        metrics['recall'].append(recall)
        metrics['f1'].append(f1)

    return metrics

# 示例混淆矩阵（3x3）
confusion_matrix = np.array([[50, 10, 5],
                             [20, 40, 10],
                             [0, 5, 60]])

metrics = calculate_metrics(confusion_matrix)

print("Precision for each class:", metrics['precision'])
print("Recall for each class:", metrics['recall'])
print("F1 for each class:", metrics['f1'])

# 打印分类报告
# 包括每个类别的精确度、召回率和F1分数
print('\n分类报告:')
print(classification_report(y_test, y_pred))