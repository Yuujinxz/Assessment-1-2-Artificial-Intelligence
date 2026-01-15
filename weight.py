import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load dataset
data = pd.read_csv(
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
    sep="\t",
    header=None,
    names=["label","message"]
)
data["label"] = data["label"].map({"ham":0,"spam":1})

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    data["message"], data["label"], test_size=0.2, random_state=42
)

# Algorithm 1: keyword rule
spam_keywords = ["free","win","winner","offer","money","cash","urgent","claim","click","prize","credit","lotto"]
def keyword_rule(msg):
    msg = msg.lower()
    return 1 if any(word in msg for word in spam_keywords) else 0
y_pred_keyword = X_test.apply(keyword_rule)

# Algorithm 2: weighted scoring
weights = {"free":2,"win":2,"winner":2,"prize":2,"urgent":2,"claim":2,"lotto":3,"cash":2,"offer":1,"money":1,"credit":1}
def weighted_rule(msg, threshold=4):
    msg = msg.lower()
    score = sum(weights[w] for w in weights if w in msg)
    if re.search(r"http|www|\.com", msg):
        score += 3
    return 1 if score>=threshold else 0
y_pred_weighted = X_test.apply(weighted_rule)

# Metrics
def report(name,pred):
    print(name)
    print("Accuracy:", accuracy_score(y_test,pred))
    print("Precision:", precision_score(y_test,pred))
    print("Recall:", recall_score(y_test,pred))
    print("F1-score:", f1_score(y_test,pred))
    print()
report("Keyword Rule",y_pred_keyword)
report("Weighted Rule",y_pred_weighted)