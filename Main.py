"""
Fraud Detection in Banking Data by Machine Learning Techniques
- Works with Blockchain_Fraud.csv and testData.csv
- No keras/tensorflow required (Python 3.14 compatible)
- Comparison Graph auto-detects whichever algorithms have been run
"""

from tkinter import messagebox, END, Scrollbar, Label, Button, Text
import tkinter
from tkinter import filedialog
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import normalize
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
import webbrowser
import os
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# STATE
# ─────────────────────────────────────────────────────────────────────────────
dataset_raw   = None   # original DataFrame after loading
X             = None   # full normalized feature array
Y             = None   # full label array
X_train       = None
X_test        = None
y_train       = None
y_test        = None
predict_cls   = None   # saved model for Predict Fraud button
feature_cols  = []     # column names used as features

# Results stored per algorithm name
results = {}           # { "Random Forest": {Accuracy, Precision, Recall, F1}, ... }

# ─────────────────────────────────────────────────────────────────────────────
# HELPER — extract features correctly for this dataset
# ─────────────────────────────────────────────────────────────────────────────
SKIP_COLS = {'Unnamed: 0', 'Index', 'FLAG', 'Address',
             ' ERC20 most sent token type', ' ERC20_most_rec_token_type'}

def extract_features(df):
    df = df.copy()
    # Only fill missing values in numeric columns (string cols can't take 0)
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(0)
    cols = [c for c in df.columns
            if c not in SKIP_COLS and pd.api.types.is_numeric_dtype(df[c])]
    return df[cols].values.astype(float), cols


# ─────────────────────────────────────────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def log(msg):
    text.insert(END, str(msg) + "\n")
    text.see(END)
    text.update_idletasks()

def log_metric(algo, a, p, r, f):
    log(algo + " Accuracy  :  " + str(round(a, 4)))
    log(algo + " Precision : " + str(round(p, 4)))
    log(algo + " Recall    : " + str(round(r, 4)))
    log(algo + " FScore    : " + str(round(f, 4)))
    log("")

def ready_check():
    if X_train is None:
        messagebox.showwarning("Not Ready",
            "Please click 'Generate Train & Test Model' first.")
        return False
    return True

def compute_metrics(y_true, y_pred):
    a = accuracy_score(y_true, y_pred) * 100
    p = precision_score(y_true, y_pred, average='macro', zero_division=0) * 100
    r = recall_score(y_true, y_pred, average='macro', zero_division=0) * 100
    f = f1_score(y_true, y_pred, average='macro', zero_division=0) * 100
    return a, p, r, f

def save_result(algo, y_pred):
    a, p, r, f = compute_metrics(y_test, y_pred)
    results[algo] = {"Accuracy": a, "Precision": p, "Recall": r, "F1": f}
    log_metric(algo, a, p, r, f)


# ─────────────────────────────────────────────────────────────────────────────
# BUTTON ACTIONS
# ─────────────────────────────────────────────────────────────────────────────

def uploadDataset():
    global dataset_raw
    text.delete('1.0', END)
    fname = filedialog.askopenfilename(
        initialdir=os.getcwd(),
        title="Select Dataset CSV",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    if not fname:
        return
    try:
        dataset_raw = pd.read_csv(fname)
        log(fname + " loaded\n")
        log("Dataset before preprocessing\n")
        log(str(dataset_raw.head()))

        if 'FLAG' in dataset_raw.columns:
            counts = dataset_raw['FLAG'].value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(7, 4))
            bars = ax.bar(
                ['Normal (0)', 'Fraud (1)'],
                [counts.get(0, 0), counts.get(1, 0)],
                color=['steelblue', 'tomato'], edgecolor='black', width=0.5
            )
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 30,
                        str(int(bar.get_height())),
                        ha='center', fontweight='bold')
            ax.set_title(
                "Blockchain Fraud Detection Graph\n0 = Normal Transaction  |  1 = Fraud Transaction",
                fontsize=12
            )
            ax.set_ylabel("Number of Records")
            ax.set_ylim(0, max(counts) * 1.15)
            plt.tight_layout()
            plt.show()
        else:
            messagebox.showwarning("Warning", "Column 'FLAG' not found in dataset.")
    except Exception as e:
        messagebox.showerror("Error", "Failed to load dataset:\n" + str(e))


def trainTest():
    global X, Y, X_train, X_test, y_train, y_test, feature_cols, results

    if dataset_raw is None:
        messagebox.showwarning("Warning", "Please upload a dataset first.")
        return

    text.delete('1.0', END)
    results = {}   # reset results when re-splitting

    try:
        X_raw, feature_cols = extract_features(dataset_raw)
        Y_raw = dataset_raw['FLAG'].values.astype(int)

        X_norm = normalize(X_raw)

        # Shuffle
        idx = np.random.permutation(len(X_norm))
        X_norm = X_norm[idx]
        Y_raw  = Y_raw[idx]

        # Limit to 5000
        X_norm = X_norm[:5000]
        Y_raw  = Y_raw[:5000]

        X = X_norm
        Y = Y_raw

        X_train, X_test, y_train, y_test = train_test_split(
            X, Y, test_size=0.2, random_state=42, stratify=Y
        )

        log("Dataset after features normalization\n")
        log(str(X))
        log("\nTotal records found in dataset : " + str(X.shape[0]))
        log("Total features found in dataset: " + str(X.shape[1]) + "\n")
        log("Dataset Train and Test Split\n")
        log("80% dataset records used to train ML algorithms : " + str(X_train.shape[0]))
        log("20% dataset records used to test  ML algorithms : " + str(X_test.shape[0]))

    except Exception as e:
        messagebox.showerror("Preprocessing Error", str(e))


def runLogisticRegression():
    if not ready_check(): return
    text.delete('1.0', END)
    try:
        log("Training Logistic Regression...")
        m = LogisticRegression(max_iter=1000, random_state=42)
        m.fit(X_train, y_train)
        save_result("Logistic Regression", m.predict(X_test))
    except Exception as e:
        messagebox.showerror("Error", str(e))


def runMLP():
    if not ready_check(): return
    text.delete('1.0', END)
    try:
        log("Training MLP...")
        m = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42)
        m.fit(X_train, y_train)
        save_result("MLP", m.predict(X_test))
    except Exception as e:
        messagebox.showerror("Error", str(e))


def runNaiveBayes():
    if not ready_check(): return
    text.delete('1.0', END)
    try:
        log("Training Naive Bayes...")
        m = GaussianNB()
        m.fit(X_train, y_train)
        save_result("Naive Bayes", m.predict(X_test))
    except Exception as e:
        messagebox.showerror("Error", str(e))


def runAdaBoost():
    if not ready_check(): return
    text.delete('1.0', END)
    try:
        log("Training AdaBoost...")
        m = AdaBoostClassifier(n_estimators=100, random_state=42)
        m.fit(X_train, y_train)
        save_result("AdaBoost", m.predict(X_test))
    except Exception as e:
        messagebox.showerror("Error", str(e))


def runDT():
    if not ready_check(): return
    text.delete('1.0', END)
    try:
        log("Training Decision Tree...")
        m = DecisionTreeClassifier(random_state=42)
        m.fit(X_train, y_train)
        save_result("Decision Tree", m.predict(X_test))
    except Exception as e:
        messagebox.showerror("Error", str(e))


def runSVM():
    if not ready_check(): return
    text.delete('1.0', END)
    try:
        log("Training SVM (this may take a moment)...")
        m = svm.SVC(kernel='rbf', random_state=42)
        m.fit(X_train, y_train)
        save_result("SVM", m.predict(X_test))
    except Exception as e:
        messagebox.showerror("Error", str(e))


def runRF():
    global predict_cls
    if not ready_check(): return
    text.delete('1.0', END)
    try:
        log("Training Random Forest...")
        m = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        m.fit(X_train, y_train)
        predict_cls = m
        save_result("Random Forest", m.predict(X_test))
    except Exception as e:
        messagebox.showerror("Error", str(e))


def runDeepNetwork():
    if not ready_check(): return
    text.delete('1.0', END)
    try:
        log("Training Deep Neural Network (3 hidden layers: 256 -> 128 -> 64)...")
        m = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation='relu', solver='adam',
            max_iter=400, random_state=42,
            early_stopping=True, validation_fraction=0.1
        )
        m.fit(X_train, y_train)
        save_result("Deep Neural Network", m.predict(X_test))
    except Exception as e:
        messagebox.showerror("Error", str(e))


def predict():
    global predict_cls
    if predict_cls is None:
        messagebox.showwarning(
            "No Model",
            "Please run 'Run Random Forest Algorithm' first.\n"
            "It will be used to make predictions on new data."
        )
        return

    fname = filedialog.askopenfilename(
        initialdir=os.getcwd(),
        title="Select Test CSV",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    if not fname:
        return

    text.delete('1.0', END)
    try:
        df_test = pd.read_csv(fname)
        X_raw, cols = extract_features(df_test)
        X_norm = normalize(X_raw)

        # Align feature count with training
        train_ncols = X_train.shape[1]
        if X_norm.shape[1] > train_ncols:
            X_norm = X_norm[:, :train_ncols]
        elif X_norm.shape[1] < train_ncols:
            pad = np.zeros((X_norm.shape[0], train_ncols - X_norm.shape[1]))
            X_norm = np.hstack([X_norm, pad])

        preds = predict_cls.predict(X_norm)
        normal_count = int(np.sum(preds == 0))
        fraud_count  = int(np.sum(preds == 1))

        log("Predictions using Random Forest on: " + os.path.basename(fname) + "\n")
        for i, p in enumerate(preds):
            label = "NORMAL" if p == 0 else "FRAUD"
            log("Test DATA : " + str(X_raw[i]) + " ===> PREDICTED AS " + label)
            log("")

        log("=" * 60)
        log("  Summary:  Normal = " + str(normal_count) + "   |   Fraud = " + str(fraud_count))
        log("=" * 60)

    except Exception as e:
        messagebox.showerror("Prediction Error", str(e))


# ─────────────────────────────────────────────────────────────────────────────
# COMPARISON GRAPH
# Works for ANY number of algorithms that have been run (1 to 8)
# ─────────────────────────────────────────────────────────────────────────────
def graph():
    if not results:
        messagebox.showwarning(
            "No Results",
            "Please run at least one algorithm before generating the comparison graph."
        )
        return

    algo_names = list(results.keys())
    n = len(algo_names)
    best = max(results, key=lambda k: results[k]["Accuracy"])

    # ── HTML Report ──────────────────────────────────────────────────────────
    rows_html = ""
    for algo in algo_names:
        m = results[algo]
        style = ' style="background:#d4edda;font-weight:bold;"' if algo == best else ''
        rows_html += (
            "<tr" + style + ">"
            "<td>" + algo + "</td>"
            "<td>" + str(round(m['Accuracy'],  4)) + "</td>"
            "<td>" + str(round(m['Precision'], 4)) + "</td>"
            "<td>" + str(round(m['Recall'],    4)) + "</td>"
            "<td>" + str(round(m['F1'],        4)) + "</td>"
            "</tr>"
        )

    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>Fraud Detection Results</title>"
        "<style>"
        "body{font-family:Arial,sans-serif;background:#f4f6f8;padding:30px;}"
        "h2{color:#2c3e50;text-align:center;}"
        "p{text-align:center;color:#555;}"
        "table{border-collapse:collapse;width:85%;margin:20px auto;"
        "background:#fff;box-shadow:0 2px 10px rgba(0,0,0,.12);}"
        "th{background:#2c3e50;color:#fff;padding:13px 18px;text-align:center;}"
        "td{padding:11px 18px;text-align:center;border-bottom:1px solid #ddd;}"
        "tr:hover{background:#eaf3fb;}"
        "</style></head><body>"
        "<h2>Fraud Detection in Banking Data — Algorithm Comparison</h2>"
        "<p>Algorithms run: <strong>" + str(n) + "</strong> &nbsp;|&nbsp; "
        "Best model: <strong>" + best + "</strong> "
        "(" + str(round(results[best]['Accuracy'], 2)) + "% accuracy)</p>"
        "<table>"
        "<tr><th>Algorithm</th><th>Accuracy (%)</th>"
        "<th>Precision (%)</th><th>Recall (%)</th><th>F-Score (%)</th></tr>"
        + rows_html +
        "</table></body></html>"
    )

    with open("table.html", "w") as f:
        f.write(html)
    webbrowser.open("file://" + os.path.abspath("table.html"), new=2)

    # ── Bar Chart ────────────────────────────────────────────────────────────
    metrics    = ["Accuracy", "Precision", "Recall", "F1"]
    bar_colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
    x          = np.arange(n)
    bar_width  = 0.20

    fig, ax = plt.subplots(figsize=(max(10, n * 2.0), 6))

    for i, (metric, color) in enumerate(zip(metrics, bar_colors)):
        vals = [results[a][metric] for a in algo_names]
        bars = ax.bar(
            x + i * bar_width, vals, bar_width,
            label=metric, color=color, edgecolor='black', linewidth=0.4
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                str(round(val, 1)),
                ha='center', va='bottom', fontsize=7, rotation=90
            )

    ax.set_xticks(x + bar_width * 1.5)
    ax.set_xticklabels(algo_names, rotation=20, ha='right', fontsize=10)
    ax.set_ylim(0, 125)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title(
        "Algorithm Performance Comparison  ("
        + str(n) + " algorithm" + ("s" if n > 1 else "") + " run)",
        fontsize=13, fontweight='bold'
    )
    ax.legend(loc='upper right', fontsize=10)
    ax.yaxis.grid(True, linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# UI LAYOUT  (identical button positions to original)
# ─────────────────────────────────────────────────────────────────────────────
main = tkinter.Tk()
main.title("Fraud Detection in Banking Data by Machine Learning Techniques")
main.geometry("1300x800")
main.config(bg='LightSkyBlue')

font_title = ('times', 16, 'bold')
title = Label(main,
              text='Fraud Detection in Banking Data by Machine Learning Techniques')
title.config(bg='greenyellow', fg='dodger blue', font=font_title,
             height=3, width=120)
title.place(x=0, y=5)

font_text = ('times', 12, 'bold')
text = Text(main, height=20, width=150)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=50, y=120)
text.config(font=font_text)

font_btn = ('times', 13, 'bold')

Button(main, text="Upload & Preprocess Dataset",
       command=uploadDataset, font=font_btn).place(x=50,  y=550)

Button(main, text="Generate Train & Test Model",
       command=trainTest, font=font_btn).place(x=330, y=550)

Button(main, text="Run Logistic Regression Algorithm",
       command=runLogisticRegression, font=font_btn).place(x=630, y=550)

Button(main, text="Run MLP Algorithm",
       command=runMLP, font=font_btn).place(x=950, y=550)

Button(main, text="Run Naive Bayes Algorithm",
       command=runNaiveBayes, font=font_btn).place(x=50,  y=600)

Button(main, text="Run AdaBoost Algorithm",
       command=runAdaBoost, font=font_btn).place(x=330, y=600)

Button(main, text="Run Decision Tree Algorithm",
       command=runDT, font=font_btn).place(x=630, y=600)

Button(main, text="Run SVM Algorithm",
       command=runSVM, font=font_btn).place(x=950, y=600)

Button(main, text="Run Random Forest Algorithm",
       command=runRF, font=font_btn).place(x=50,  y=650)

Button(main, text="Run Deep Network Algorithm",
       command=runDeepNetwork, font=font_btn).place(x=330, y=650)

Button(main, text="Comparison Graph",
       command=graph, font=font_btn).place(x=630, y=650)

Button(main, text="Predict Fraud",
       command=predict, font=font_btn).place(x=950, y=650)

main.mainloop()
