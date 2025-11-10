# phishing_app.py
import streamlit as st
import pandas as pd
import numpy as np
from urllib.parse import urlparse
import tldextract
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt

st.set_page_config(page_title="Phishing Detector (Demo)", layout="centered")

# -------------------------
# 1) Feature extraction
# -------------------------
SUSPICIOUS_WORDS = ["secure", "account", "webscr", "login", "signin", "bank", "update", "confirm", "verify"]

def is_ip_address(hostname):
    # try simple numeric check for IPv4
    parts = hostname.split(':')[0].split('.')
    if len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts):
        return 1
    return 0

def extract_url_features(url: str):
    try:
        if not url.startswith(("http://", "https://")):
            # assume http if scheme missing to parse reliably
            url2 = "http://" + url
        else:
            url2 = url
        parsed = urlparse(url2)
        ext = tldextract.extract(url2)
        host = parsed.netloc
    except Exception:
        parsed = urlparse("http://" + url)
        ext = tldextract.extract("http://" + url)
        host = parsed.netloc

    features = {}
    features['url_length'] = len(url)
    features['has_https'] = 1 if parsed.scheme == 'https' else 0
    features['count_at'] = url.count('@')
    features['count_double_slash'] = url.count('//')  # sometimes suspicious placements
    features['count_hyphen'] = url.count('-')
    features['count_dot'] = url.count('.')
    features['count_digits'] = sum(c.isdigit() for c in url)
    features['count_www'] = 1 if 'www.' in url else 0
    features['is_ip'] = is_ip_address(host)
    # subdomain levels: if subdomain empty -> 0; else count segments
    subdomain = ext.subdomain
    features['subdomain_level'] = 0 if not subdomain else len(subdomain.split('.'))
    # suspicious words
    features['suspicious_word_count'] = sum(1 for w in SUSPICIOUS_WORDS if w in url.lower())
    # ratio digits to length
    features['digit_ratio'] = features['count_digits'] / features['url_length'] if features['url_length']>0 else 0

    return features

# -------------------------
# 2) Prepare small demo dataset (for training)
# NOTE: For production use, replace with real phishing dataset (UCI/PhishTank/etc.)
# -------------------------
def create_demo_dataset():
    # This is synthetic demo data — replace with real labeled dataset for real accuracy
    rows = []
    # safe examples
    safe_examples = [
        "https://www.google.com",
        "https://openai.com",
        "https://en.wikipedia.org/wiki/Main_Page",
        "https://bank.kz",
        "https://shop.example.com/product/123"
    ]
    phishing_examples = [
        "http://secure-login-bank.example.com/login.php",
        "http://verify-account.example.ru/update",
        "http://123.45.67.89/login",
        "http://www.bank-secure-login.com",
        "http://confirm-payments.example.login"
    ]
    for u in safe_examples:
        f = extract_url_features(u)
        f['label'] = 0
        rows.append(f)
    for u in phishing_examples:
        f = extract_url_features(u)
        f['label'] = 1
        rows.append(f)

    # add some randomized samples to enlarge dataset slightly
    import random, string
    for i in range(100):
        if random.random() < 0.6:
            # safe-ish
            domain = ''.join(random.choices(string.ascii_lowercase, k=8)) + ".com"
            u = f"https://www.{domain}/p/{random.randint(1,10000)}"
            label = 0
        else:
            # phishing-ish
            domain = random.choice(["secure", "login", "account", "verify"]) + "-" + ''.join(random.choices(string.ascii_lowercase, k=6)) + ".ru"
            u = f"http://{domain}/update/{random.randint(1,999)}"
            label = 1
        f = extract_url_features(u)
        f['label'] = label
        rows.append(f)

    df = pd.DataFrame(rows)
    df = df.fillna(0)
    return df

df = create_demo_dataset()
FEATURES = ['url_length', 'has_https', 'count_at', 'count_double_slash', 'count_hyphen',
            'count_dot', 'count_digits', 'count_www', 'is_ip', 'subdomain_level',
            'suspicious_word_count', 'digit_ratio']

# -------------------------
# 3) Train three models
# -------------------------
X = df[FEATURES].values
y = df['label'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

dt = DecisionTreeClassifier(random_state=0, max_depth=6)
rf = RandomForestClassifier(n_estimators=100, random_state=0)
lr = LogisticRegression(max_iter=1000)

dt.fit(X_train, y_train)
rf.fit(X_train, y_train)
lr.fit(X_train, y_train)

# quick accuracies on demo test set
y_dt = dt.predict(X_test)
y_rf = rf.predict(X_test)
y_lr = lr.predict(X_test)

acc_dt = accuracy_score(y_test, y_dt)
acc_rf = accuracy_score(y_test, y_rf)
acc_lr = accuracy_score(y_test, y_lr)

# -------------------------
# 4) Streamlit UI
# -------------------------
st.title("🔎 Phishing Detector — Demo")
st.write("URL енгізіңіз — жүйе 3 модель арқылы талдайды және фишинг/қауіпсіздік туралы шешім шығарады.")
st.markdown("**Ескерту:** Бұл demo синтетикалық деректермен дайындалған. Нақты өндірістік жүйе үшін үлкен, нақты меткаланған датасет (PhishTank, UCI) қажет.")

st.sidebar.header("Model accuracies on demo data")
st.sidebar.write(f"Decision Tree: {acc_dt*100:.1f}%")
st.sidebar.write(f"Random Forest: {acc_rf*100:.1f}%")
st.sidebar.write(f"Logistic Regression: {acc_lr*100:.1f}%")
st.sidebar.write("---")
st.sidebar.write("Tip: For reliable real-world results, train on a large labeled dataset.")

# input
url_input = st.text_input("URL енгізіңіз (мысалы: https://example.com немесе example.com)", value="")
if st.button("Analyze URL"):
    if not url_input.strip():
        st.warning("URL енгізіңіз!")
    else:
        feats = extract_url_features(url_input.strip())
        st.subheader("Extracted features")
        st.json(feats)

        X_user = np.array([[feats[f] for f in FEATURES]])
        # predictions + probabilities where supported
        pred_dt = dt.predict(X_user)[0]
        pred_rf = rf.predict(X_user)[0]
        pred_lr = lr.predict(X_user)[0]

        prob_dt = dt.predict_proba(X_user)[0][1] if hasattr(dt, "predict_proba") else None
        prob_rf = rf.predict_proba(X_user)[0][1] if hasattr(rf, "predict_proba") else None
        prob_lr = lr.predict_proba(X_user)[0][1] if hasattr(lr, "predict_proba") else None

        # show results
        st.subheader("Model results")
        def label_str(p): return "PHISHING ⚠️" if p==1 else "SAFE ✅"
        st.write(f"Decision Tree: **{label_str(pred_dt)}**" + (f" (prob ≈ {prob_dt*100:.1f}%)" if prob_dt is not None else ""))
        st.write(f"Random Forest: **{label_str(pred_rf)}**" + (f" (prob ≈ {prob_rf*100:.1f}%)" if prob_rf is not None else ""))
        st.write(f"Logistic Reg: **{label_str(pred_lr)}**" + (f" (prob ≈ {prob_lr*100:.1f}%)" if prob_lr is not None else ""))

        # majority vote
        votes = pred_dt + pred_rf + pred_lr
        majority = 1 if votes >= 2 else 0
        st.markdown("---")
        if majority == 1:
            st.error(f"Final decision (majority vote): **PHISHING ⚠️** ({votes}/3 models voted phishing)")
        else:
            st.success(f"Final decision (majority vote): **SAFE ✅** ({votes}/3 models voted phishing)")

        # optional: show feature importances for RF
        st.markdown("---")
        st.subheader("Feature importances (Random Forest)")
        importances = rf.feature_importances_
        fig, ax = plt.subplots()
        ax.barh(FEATURES, importances)
        ax.set_xlabel("Importance")
        st.pyplot(fig)
