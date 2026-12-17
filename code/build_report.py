import json, os
import pandas as pd
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

OUT = "/mnt/project-files/eecs4486/outputs_v3"
RF_LABEL = "val_recall>=0.851"  # recall-first threshold rule
SC = lambda v: v.replace("Undersampling", "Under")  # short scenario names in tables
DST = "/mnt/project-files/eecs4486/report/report-draft-LastName1-LastName2.docx"

doc = Document()
for s in doc.sections:
    s.left_margin = s.right_margin = Inches(1)
    s.top_margin = s.bottom_margin = Inches(1)

def set_font(style, size=12, bold=None):
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    rf = style._element.rPr.rFonts
    for a in ["w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"]:
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
    for a in ["w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"]: rf.set(qn(a), "Times New Roman")
    if bold is not None:
        style.font.bold = bold
    style.font.color.rgb = None

set_font(doc.styles["Normal"], 12)
for n, sz in [("Heading 1", 14), ("Heading 2", 12), ("Title", 18)]:
    set_font(doc.styles[n], sz, True)
doc.styles["Normal"].paragraph_format.space_after = Pt(6)

def P(text, bold=False, italic=False, align=None, size=None):
    p = doc.add_paragraph()
    r = p.add_run(text); r.bold = bold; r.italic = italic
    if size: r.font.size = Pt(size)
    if align == "c": p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    else: p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p

def B(text):
    p = doc.add_paragraph(style="List Bullet"); p.add_run(text)
    return p

def H(text, lvl=1): doc.add_heading(text, level=lvl)

def fig(path, caption, w=6.3):
    doc.add_picture(path, width=Inches(w))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    P(caption, italic=True, align="c", size=10)

def table(df, caption, size=9, widths=None):
    P(caption, bold=True, align="c", size=10)
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]; cell.text = ""
        r = cell.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(size)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
    doc.add_paragraph()

res = pd.read_csv(f"{OUT}/results_test.csv")
sizes = pd.read_csv(f"{OUT}/split_sizes.csv")
dist = pd.read_csv(f"{OUT}/class_distribution.csv")
tun = pd.read_csv(f"{OUT}/tuning_log.csv")

# ---------------- Title ----------------
doc.add_paragraph("Machine Learning for Fraud Detection on the PaySim Dataset", style="Title").alignment = WD_ALIGN_PARAGRAPH.CENTER
P("EECS 4486: Countermeasures to Financial Crimes, Fall 2026 (Draft Report)", align="c")
P("[Student 1 full name, student number]  ·  [Student 2 full name, student number]", align="c")
P("Presentation video (private link): [paste link here]", align="c", italic=True)

# ---------------- 1 Introduction ----------------
H("1. Introduction")
P("Mobile money services move large volumes of small payments, and a small share of them are fraudulent: an attacker takes over a "
  "customer account, transfers the balance to a mule account, and cashes it out. Detecting these transactions automatically "
  "is important because manual review cannot scale to millions of transactions per day, and because every missed fraud is a direct "
  "financial loss while every false alert costs analyst time and annoys a legitimate customer. The main technical challenge is "
  "class imbalance: in the dataset used here only 1,142 of 1,048,575 transactions (0.109%) are fraudulent, so a model that never "
  "predicts fraud is already 99.89% accurate while catching nothing.")
P("We train and compare two classifiers on the PaySim dataset [1]. Logistic Regression (LR) is a linear, probabilistic baseline that is "
  "cheap to train on a million rows and easy to interpret through its coefficients. Random Forest (RF) [2] is an ensemble of decision "
  "trees that captures non-linear interactions between features (for example, \"the transaction is a TRANSFER and it empties the "
  "account\") and is robust to skewed feature scales. Support vector machines were not selected because kernel SVM training scales "
  "roughly quadratically to cubically with the number of samples, which is impractical for 629,145 training rows (1.26 million after "
  "oversampling), and they do not produce probabilities without an extra calibration step. A single decision tree was not chosen "
  "because RF is an ensemble of such trees with lower variance at an acceptable cost. Each model is trained in five scenarios: on "
  "the original data, and after SMOTE oversampling [3] and random undersampling, each at a 1:1 and a 7:3 class ratio. Each model is "
  "evaluated at the default 0.5 threshold and at two thresholds chosen on the validation set (recall-first and best F1).")
P("Summary of findings. Random Forest clearly outperforms Logistic Regression in every scenario (test PR-AUC 0.83 to 0.91 versus "
  "0.45 to 0.70). Following feedback on the draft, the main operating rule is now recall-first: missing a fraud is treated as more "
  "costly than a false alert, so each model's threshold is the most precise one that still reaches a recall of at least 0.851 on the "
  "validation set. The best configuration is RF trained on the original data (highest test PR-AUC, 0.912). With the recall-first "
  "threshold of 0.103 it detects 198 of 228 test frauds (recall 0.868) at the cost of 39 false alerts (precision 0.835, F1 0.852). "
  "For comparison, the best-F1 threshold of 0.61 catches only 177 frauds (recall 0.776) with no false alerts. Every one of the ten "
  "models reaches test recall of 0.851 or more (to three decimals) under the recall-first rule; what separates them is how many false alerts they need "
  "to do so, from 39 (RF, original data) to almost 6,000 (LR, undersampling). Resampling to a 70:30 class mix (7:3) gives higher PR-AUC "
  "and far fewer false alerts at the default threshold than resampling to 50:50 (1:1), but neither ratio beats training on the "
  "original data. Accuracy is above 0.89 for every model and is uninformative, and ROC curves look nearly perfect (AUC ≥ 0.98) "
  "even for models whose precision is below 1%, which is why we rely on precision-recall analysis.")
P("Section 2 describes the data, preprocessing and experimental settings. Section 3 presents and discusses the results. Section 4 "
  "concludes. Appendices list the libraries, code excerpts and the division of work.")

# ---------------- 2 Data and settings ----------------
H("2. Data Preprocessing and Experiment Settings")
H("2.1 Dataset and exploratory analysis", 2)
P("PaySim simulates one month of mobile money transactions based on real logs from an African mobile money provider [1]. The course "
  "version contains the first 1,048,575 rows of the public Kaggle file, which covers simulation steps 1 to 95 (one step is one hour, "
  "so about four days). Each row has 11 columns: step, type (CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER), amount, nameOrig, "
  "oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest, isFraud (target) and isFlaggedFraud.")
bt = pd.read_csv(f"{OUT}/eda/fraud_by_type.csv")
bt["fraud_rate_pct"] = bt["fraud_rate_pct"].map(lambda v: f"{v:.3f}")
bt["transactions"] = bt["transactions"].map(lambda v: f"{v:,}")
bt.columns = ["Type", "Transactions", "Fraud", "Fraud rate (%)"]
table(bt, "Table 1. Transactions and fraud cases by transaction type (full 1,048,575 rows)")
P("Key observations: (i) there are no missing values and no duplicate rows; (ii) fraud occurs only in TRANSFER (564 cases) and "
  "CASH_OUT (578 cases), matching the take-over pattern of transferring funds to a mule and cashing out; (iii) fraudulent amounts "
  "are much larger (median 353,179 vs 76,215) and are capped at 10,000,000; (iv) in 97.1% of fraud cases the amount equals the "
  "origin's entire old balance and in 99.2% the origin's new balance is zero, versus 0% and 55.3% for legitimate transactions; "
  "(v) fraud is injected at a roughly constant rate of about 45 cases per hour, whereas legitimate volume follows a strong daily "
  "cycle, so the fraud rate is 3 to 5.5% in the early-morning hours and below 0.1% during the day. isFlaggedFraud is zero for every "
  "row in this subset. Figures for the class distribution, amount distribution and hourly volume are in the outputs/eda folder.")

H("2.2 Preprocessing and leakage", 2)
B("Removed nameOrig and nameDest: identifiers with about one million and several hundred thousand distinct values. They describe "
  "who, not how, and one-hot encoding them would be infeasible and would let the model memorise accounts.")
B("Removed isFlaggedFraud: it is the output of the simulator's own rule (flag transfers over 200,000) that is derived from the fraud "
  "logic, so it leaks label information; in this subset it is also constant (all zeros) and carries no information.")
B("Kept but flagged as leakage-prone: the four balance columns. newbalanceOrig and newbalanceDest are post-transaction values, and "
  "in PaySim fraudulent transfers follow a simulator-specific rule (the whole balance is moved, and the destination balances are often "
  "not updated). These columns make fraud almost trivially separable in simulation, so the results probably overstate what is "
  "achievable on real data. Similarly, step mostly encodes hour-of-day, which predicts fraud only because of how the simulator "
  "injects fraud; with a random (not time-ordered) split, test transactions come from the same hours as training ones.")
B("Encoded type with one-hot encoding (5 binary columns). Applied log(1 + x) to the five monetary columns to reduce their heavy right "
  "skew; this is a fixed transform with no learned parameters.")
B("Split the data with a stratified 60/20/20 split (random_state = 42) and then fitted a StandardScaler on the training set only; "
  "the same scaler transforms the validation and test sets. Scaling matters for LR (regularisation and optimisation) and for SMOTE's "
  "nearest-neighbour distances; RF is unaffected by it. The final feature vector has 11 columns.")
s2 = sizes.copy(); s2.columns = ["Set", "Total", "Fraud (positive)", "Legitimate (negative)", "Fraud rate (%)"]
s2["Fraud rate (%)"] = s2["Fraud rate (%)"].map(lambda v: f"{v:.4f}")
for c in ["Total", "Fraud (positive)", "Legitimate (negative)"]: s2[c] = s2[c].map(lambda v: f"{v:,}")
table(s2, "Table 2. Sizes and class counts of the stratified training, validation and test sets")

H("2.3 Resampling", 2)
P("Resampling is applied to the training set only; validation and test sets keep the true 0.109% fraud rate so that tuning and "
  "evaluation reflect deployment conditions. Oversampling uses SMOTE [3] (k = 5 neighbours), which creates synthetic frauds by "
  "interpolating between a fraud and one of its five nearest fraud neighbours. We chose SMOTE over random duplication because it adds "
  "new points rather than exact copies, which reduces overfitting to the 685 training frauds. Undersampling uses random undersampling, "
  "which keeps all frauds and a random subset of legitimate rows. We chose it over NearMiss because it is unbiased and cheap, and "
  "NearMiss tends to keep legitimate points that are closest to frauds, which distorts the class boundary.")
P("Each method is run at two target class ratios. The 1:1 ratio (sampling_strategy = 1.0) gives a balanced 50:50 training set. The "
  "7:3 ratio gives 70% legitimate and 30% fraud after resampling (sampling_strategy = 3/7 ≈ 0.429, the number of frauds divided by the "
  "number of legitimate rows). A full 50:50 balance is an extreme distortion of a 0.1% problem; 7:3 still gives the model hundreds of "
  "times more fraud than it would naturally see, but it creates fewer synthetic frauds (SMOTE) or discards fewer legitimate rows "
  "(undersampling). Together with the original data this gives five training scenarios per model (Table 3).")
d2 = dist.copy(); d2.columns = ["Scenario", "Training rows", "Fraud", "Legitimate", "Fraud share (%)"]
d2["Fraud share (%)"] = d2["Fraud share (%)"].map(lambda v: f"{v:.3f}")
for c in ["Training rows", "Fraud", "Legitimate"]: d2[c] = d2[c].map(lambda v: f"{v:,}")
table(d2, "Table 3. Training set class distribution before and after resampling (1:1 = 50:50, 7:3 = 70% legitimate : 30% fraud)")
P("SMOTE 1:1 doubles the training set to 1,256,920 rows, while SMOTE 7:3 adds 268,655 synthetic frauds for 897,800 rows. "
  "Undersampling 1:1 shrinks the training set to 1,370 rows and 7:3 to 2,283 rows, so both discard more than 99.7% of the legitimate "
  "examples, which is the main reason their models are worse (Section 3).")

H("2.4 Models, hyperparameters and tuning", 2)
P("Logistic Regression: L2 penalty, L-BFGS solver (a full-batch quasi-Newton optimiser, so there is no learning rate, batch size or "
  "epoch count), max_iter = 2000, tolerance 1e-4. Tuned parameter: inverse regularisation strength C ∈ {0.01, 0.1, 1, 10, 100, 1000}. "
  "Random Forest: 100 trees, Gini impurity, bootstrap sampling, majority vote, random_state = 42. Tuned parameters: the number of "
  "features considered at each split, max_features ∈ {√11 ≈ 3, 0.5 × 11 ≈ 5}, max_depth ∈ {10, 20, None} and min_samples_leaf ∈ "
  "{1, 5} (12 combinations). Class weights were left at their default so "
  "that the effect of resampling is isolated.")
P("Procedure (identical for both models and all scenarios): for each grid point we train on the (resampled) training set, score the "
  "untouched validation set and record the validation PR-AUC (average precision). PR-AUC is used for model selection because it is "
  "threshold-independent and focuses on the minority class. The configuration with the highest validation PR-AUC is kept. Its "
  "classification threshold is then chosen on the validation set with two rules. The recall-first rule, our main operating point, "
  "takes every threshold whose validation recall is at least 0.851 and keeps the one with the highest validation precision; when "
  "several are equally precise it keeps the lowest, which catches the most frauds. The best-F1 rule, used in the draft, keeps the "
  "threshold that maximises validation F1 and is reported for comparison. Neither rule looks at the test set, which is used once, at "
  "the end, for the 0.5 threshold and both tuned thresholds. Training times were measured on a 4-core machine.")
best = res[res.threshold_type == "val_best_F1"][["model", "scenario", "best_params", "val_pr_auc", "threshold", "log_loss", "fit_seconds"]].copy()
rf_ = res[res.threshold_type == RF_LABEL].set_index(["model", "scenario"])
best["thr_r"] = [rf_.loc[(m, s), "threshold"] for m, s in zip(best.model, best.scenario)]
best = best[["model", "scenario", "best_params", "val_pr_auc", "thr_r", "threshold", "log_loss", "fit_seconds"]]
best["log_loss"] = best["log_loss"].map(lambda v: f"{v:.4f}")
best["best_params"] = best["best_params"].map(lambda s: ", ".join(f"{k}={v}" for k, v in json.loads(s).items()).replace("max_depth", "depth").replace("max_features", "feat").replace("min_samples_leaf", "leaf").replace("None", "∞"))
best["scenario"] = best["scenario"].map(SC)
best["val_pr_auc"] = best["val_pr_auc"].map(lambda v: f"{v:.3f}")
best["thr_r"] = best["thr_r"].map(lambda v: f"{v:.3f}")
best["threshold"] = best["threshold"].map(lambda v: f"{v:.3f}")
best["fit_seconds"] = best["fit_seconds"].map(lambda v: f"{v:.1f}")
best["model"] = best["model"].replace({"LogisticRegression": "LR", "RandomForest": "RF"})
best.columns = ["Model", "Scenario", "Selected hyperparameters", "Val PR-AUC", "Recall-first thr.", "Best-F1 thr.", "Test log loss", "Fit time (s)"]
table(best, "Table 4. Selected hyperparameters (depth = max_depth, feat = max_features, leaf = min_samples_leaf), validation PR-AUC, thresholds chosen on validation, test log loss and training time. Under = undersampling.", size=8)
P("LR chose weak regularisation on the original data (validation PR-AUC rises from 0.531 at C = 0.01 to 0.684 at C = 10 and "
  "is flat after that), which is expected with 629,145 rows and only 11 features. On resampled data C made little difference. "
  "RF preferred deep trees on the original and SMOTE data. The full search is in outputs_v3/tuning_log.csv. LR trains in about 1 to 3 "
  "seconds. The selected RF needs about 30 s on the original data and 35 s after SMOTE, and the whole 12-point RF grid takes several "
  "minutes per scenario, which is affordable but shows the computational cost of oversampling.")

H("2.5 Performance metrics", 2)
P("With TP, FP, FN and TN from the confusion matrix (fraud is positive): Accuracy = (TP+TN)/N; Recall (true positive rate) = "
  "TP/(TP+FN); Precision = TP/(TP+FP); F1 = 2·Precision·Recall/(Precision+Recall); False negative rate = 1 − Recall = FN/(TP+FN), the "
  "share of frauds missed; False alert rate = 1 − Precision = FP/(TP+FP), the share of alerts that are false; Specificity (true "
  "negative rate) = TN/(TN+FP). Because missed frauds matter most here, recall and the number of false alerts needed to achieve it are the primary criteria. PR-AUC is the average precision over all thresholds [4]; ROC-AUC is reported for comparison. "
  "Cohen's kappa = (Accuracy − Accuracy_exp)/(1 − Accuracy_exp) compares accuracy with that of a random classifier with the same "
  "class proportions, so unlike accuracy it is near 0 for a trivial classifier. Log loss = −mean[y·ln p + (1 − y)·ln(1 − p)] "
  "measures how well the predicted probabilities themselves match the labels, independently of any threshold.")

# ---------------- 3 Results ----------------
H("3. Results and Discussion")
SHORT = {"LogisticRegression": "LR", "RandomForest": "RF"}
rr = res[res.threshold_type == RF_LABEL].copy()
P("Table 5 is the main results table. It lists, for every model and training scenario at its recall-first threshold, the four "
  "outcome counts on the test set (TP = frauds caught, FP = false alerts, FN = frauds missed, TN = legitimate transactions correctly "
  "passed) together with recall, precision, F1 and the false alert rate. It replaces the confusion-matrix plots of the draft: each "
  "row holds the same four numbers as one confusion matrix, but the rows can be compared directly.")
t5 = rr[["model", "scenario", "threshold", "TP", "FP", "FN", "TN", "recall", "precision", "f1", "false_alert_rate"]].copy()
t5["model"] = t5["model"].replace(SHORT); t5["scenario"] = t5["scenario"].map(SC)
t5["threshold"] = t5["threshold"].map(lambda v: f"{v:.3f}")
for c in ["FP", "TN"]: t5[c] = t5[c].map(lambda v: f"{v:,}")
for c in ["recall", "precision", "f1", "false_alert_rate"]: t5[c] = t5[c].map(lambda v: f"{v:.3f}")
t5.columns = ["Model", "Scenario", "Thr.", "TP", "FP", "FN", "TN", "Recall", "Precision", "F1", "False alert rate"]
table(t5, "Table 5. Test-set results at the recall-first threshold (validation recall ≥ 0.851, highest validation precision). "
          "209,715 test transactions, 228 frauds. False alert rate = FP/(TP+FP).", size=8)
t = res.copy()
t["model"] = t["model"].replace(SHORT); t["scenario"] = t["scenario"].map(SC)
t["Rule"] = t["threshold_type"].replace({"default_0.5": "0.5", "val_best_F1": "best F1", RF_LABEL: "recall-first"})
mt = t[["model", "scenario", "Rule", "threshold", "TP", "FP", "FN", "accuracy", "recall", "precision", "f1", "false_alert_rate", "specificity", "kappa", "pr_auc"]].copy()
mt["threshold"] = mt["threshold"].map(lambda v: f"{v:.3f}")
mt["FP"] = mt["FP"].map(lambda v: f"{v:,}")
for c in ["accuracy", "recall", "precision", "f1", "false_alert_rate", "specificity", "kappa", "pr_auc"]:
    mt[c] = mt[c].map(lambda v, c=c: f"{v:.4f}" if c in ["accuracy", "specificity"] else f"{v:.3f}")
mt.columns = ["Model", "Scenario", "Rule", "Thr.", "TP", "FP", "FN", "Acc.", "Recall", "Prec.", "F1", "FAR", "Spec.", "Kappa", "PR-AUC"]
table(mt, "Table 6. All test-set metrics for every model, scenario and threshold rule. FAR = false alert rate, Acc. = accuracy, "
          "Prec. = precision, Spec. = specificity, Kappa = Cohen's kappa. FNR = 1 − recall. TN = 209,487 − FP.", size=7)

H("3.1 Model comparison", 2)
P("Random Forest dominates Logistic Regression. Under the recall-first rule every model reaches the required recall on the test set "
  "(0.851 to 0.877; the lowest, LR on the original data, is 194/228 = 0.8509), so the comparison comes down to the price paid in false alerts. RF needs 39 to 312 false alerts, while LR needs "
  "1,531 to 5,916, so fewer than 12% of LR's alerts are real fraud. RF's PR-AUC (0.83 to 0.91) is also far above LR's (0.45 to 0.70). "
  "The reason is visible in the EDA: fraud is defined by a conjunction of conditions (type is TRANSFER or CASH_OUT, the amount equals "
  "the old balance, the new balance is zero). Trees express such interactions with a few splits, whereas LR can only add weighted "
  "features and cannot represent \"amount equals oldbalanceOrg\" without an engineered feature. The feature importances confirm "
  "that RF relies on step, amount, oldbalanceOrg and newbalanceDest (Figure 2), and LR's largest coefficients are on oldbalanceOrg "
  "and newbalanceOrig, i.e. a large balance that is emptied.")

H("3.2 Effect of resampling and of the resampling ratio", 2)
P("Resampling did not improve ranking quality over the original data. For RF, PR-AUC is 0.912 (original), 0.906 (SMOTE 1:1), "
  "0.910 (SMOTE 7:3), 0.828 (undersampling 1:1) and 0.865 (undersampling 7:3); for LR it is 0.698, 0.447, 0.496, 0.544 and 0.555. "
  "Undersampling hurts because the model sees fewer than 1,600 of 628,460 legitimate examples and cannot learn the variety of "
  "legitimate behaviour. SMOTE is roughly neutral for RF but clearly harmful for LR. Two likely reasons: SMOTE interpolates the "
  "one-hot type columns, creating synthetic frauds with fractional types (for example 0.4·TRANSFER + 0.6·CASH_OUT), and interpolation "
  "between two frauds breaks the exact relationship amount = oldbalanceOrg that characterises PaySim fraud. SMOTE-NC, which handles "
  "categorical features properly, would be a better choice in future work.")
P("The 7:3 ratio is better than 1:1 for every model and both methods. PR-AUC rises in all four cases, most for RF with undersampling "
  "(0.828 to 0.865, because 7:3 keeps 1,598 instead of 685 legitimate rows) and LR with SMOTE (0.447 to 0.496, because fewer "
  "synthetic points are created). Under the recall-first rule, RF with undersampling needs 166 false alerts at 7:3 versus 312 at "
  "1:1 to reach the same recall, and RF with SMOTE needs 47 versus 57. The ratio also controls how far predicted probabilities are "
  "shifted. Training on a 50:50 mix tells the model that fraud is about 460 times more common than it really is; 7:3 still inflates it "
  "about 275 times. At the default 0.5 threshold, LR with SMOTE raises 21,874 false alerts at 1:1 and 8,584 at 7:3, and RF with "
  "undersampling 6,044 at 1:1 and 1,825 at 7:3. Test log loss roughly halves from 1:1 to 7:3 (Table 4). Even so, no resampled "
  "scenario beats the RF trained on the original data, which needs the fewest false alerts of all (39) to reach the recall target. "
  "Accuracy stays above 0.89 for every row and cannot tell any of this apart; Cohen's kappa does (0.02 for LR with either 1:1 resampling and 0.07 for RF with undersampling 1:1, all at 0.5).")

H("3.3 Choosing the threshold: recall first", 2)
P("The draft chose each threshold by best validation F1, which treats a missed fraud and a false alert as equally bad. For the best "
  "RF this gave threshold 0.61 and test recall 0.776: 51 of 228 frauds were missed in exchange for zero false alerts. In fraud "
  "detection a missed fraud is a direct loss, while a false alert costs a short analyst review, so we now require a minimum recall "
  "of 0.851 and accept the false alerts that come with it. The threshold is still chosen on the validation set only, so the test "
  "results remain an unbiased estimate. For RF on the original data the recall-first threshold is 0.103 (validation recall 0.852, "
  "validation precision 0.771). On the test set it catches 21 more frauds than the best-F1 threshold (198 vs 177) and raises 39 "
  "false alerts, about two false alerts for every extra fraud caught; precision is 0.835 and F1 0.852, close to the best-F1 value "
  "of 0.874. The rule generalised well: all ten models met the 0.851 recall target on the test set to three decimals (Table 5).")
sw = pd.read_csv(f"{OUT}/recall_target_sweep_test.csv")
sw = sw[sw.model == "RandomForest"].copy()
sw = sw[["scenario", "val_recall_target", "threshold", "TP", "FP", "FN", "recall", "precision", "f1"]]
sw["val_recall_target"] = sw["val_recall_target"].map(lambda v: f"≥ {v:.3f}".rstrip("0"))
sw["threshold"] = sw["threshold"].map(lambda v: f"{v:.3f}"); sw["scenario"] = sw["scenario"].map(SC)
sw["FP"] = sw["FP"].map(lambda v: f"{v:,}")
for c in ["recall", "precision", "f1"]: sw[c] = sw[c].map(lambda v: f"{v:.3f}")
sw.columns = ["RF scenario", "Val recall target", "Thr.", "TP", "FP", "FN", "Test recall", "Test precision", "Test F1"]
table(sw, "Table 7. Cost of higher recall targets for Random Forest. Each threshold is chosen on validation; test results shown.", size=8)
P("Table 7 shows what stricter recall targets would cost. For RF on the original data, asking for validation recall of 0.90 "
  "catches 11 more test frauds (209) but raises 226 false alerts (precision 0.480), and 0.95 catches 217 frauds with 1,435 false "
  "alerts (precision 0.131). Beyond about 0.87 recall each additional fraud costs roughly 17 to 150 false alerts, which is why we "
  "set the target at the required 0.851 rather than higher. If the institution can review more alerts, the same table gives the "
  "threshold for a higher target directly. For the resampled models the recall-first thresholds are higher (0.60 to 0.88) because "
  "their probabilities are inflated, which again shows that the threshold must be chosen for the training mix actually used.")

H("3.4 ROC versus precision-recall curves", 2)
P("All ROC curves (Figure 1, top) hug the top-left corner with AUC between 0.984 and 0.999, including LR with SMOTE 1:1 whose PR-AUC "
  "is only 0.447. ROC plots recall against the false positive rate FP/(FP+TN), and with 209,487 legitimate test transactions even "
  "1,000 false alerts is a false positive rate under 0.5%, which is invisible on the ROC axis. Precision-recall curves (Figure 1, "
  "bottom) use precision instead, which counts false alerts relative to true detections, so they expose the differences between "
  "models and scenarios. For heavily imbalanced problems the PR curve is therefore the more informative of the two [4], and the "
  "random baseline on it is the prevalence (0.0011), not 0.5.")
fig(f"{OUT}/plots/roc_curves.png", "", w=5.6)
fig(f"{OUT}/plots/pr_curves.png", "Figure 1. Test ROC curves (top) and precision-recall curves (bottom) for each model and scenario.", w=5.6)
fig(f"{OUT}/plots/feature_importance.png", "Figure 2. RF feature importance and LR standardised coefficients (original scenario).", w=5.6)

H("3.5 Limitations", 2)
B("Synthetic data: PaySim fraud follows a fixed script (empty the account, transfer, cash out), so the balance features make it far "
  "easier to detect than real fraud. Performance on real data would be lower.")
B("Leakage-prone features: post-transaction balances and step (hour of day) carry simulator artifacts; an ablation without them, and "
  "a time-ordered split, would give a more honest estimate.")
B("Small number of positives: the test set has 228 frauds, so one fraud changes recall by 0.44 percentage points, and the validation "
  "set has 229, so the recall-first threshold rests on a few frauds near the boundary; differences of a few frauds are within noise.")
B("Subset of the data: only the first 95 of 743 hours are used, so long-term patterns are not represented.")
B("Method limitations: SMOTE on one-hot columns (Section 3.2); a single grid search with one split, without cross-validation; the "
  "0.851 recall target is a fixed requirement rather than one derived from the actual costs of a missed fraud and a false alert.")

# ---------------- 4 Conclusion ----------------
H("4. Conclusion")
P("We built a reproducible pipeline that trains Logistic Regression and Random Forest on the PaySim data under five class-balance "
  "scenarios: the original data, and SMOTE oversampling and random undersampling at both 1:1 and 7:3 class ratios. Random Forest is "
  "the better model in every scenario because fraud in PaySim is a non-linear combination of features. The best result is RF trained "
  "on the original data (highest PR-AUC, 0.912). With a recall-first threshold of 0.103, chosen on validation to guarantee recall of "
  "at least 0.851, it catches 198 of 228 test frauds (recall 0.868) with 39 false alerts (precision 0.835, F1 0.852), 21 more frauds "
  "than the best-F1 threshold. A 7:3 resampling ratio is consistently better than 1:1, but neither improves on the original data; "
  "resampling mainly inflates predicted probabilities. Choosing the threshold on the validation set, with a rule that reflects the "
  "higher cost of missed fraud, is a cheaper and more effective way to handle imbalance in this problem. Accuracy and ROC-AUC are "
  "misleading for such data, and recall, precision, false alert counts and the precision-recall curve should be used instead.")

# ---------------- References ----------------
H("5. References")
for r in [
    "[1] E. A. Lopez-Rojas, A. Elmir and S. Axelsson, \"PaySim: A financial mobile money simulator for fraud detection,\" in Proc. 28th European Modeling and Simulation Symposium (EMSS), 2016.",
    "[2] L. Breiman, \"Random forests,\" Machine Learning, vol. 45, no. 1, pp. 5–32, 2001.",
    "[3] N. V. Chawla, K. W. Bowyer, L. O. Hall and W. P. Kegelmeyer, \"SMOTE: Synthetic minority over-sampling technique,\" Journal of Artificial Intelligence Research, vol. 16, pp. 321–357, 2002.",
    "[4] T. Saito and M. Rehmsmeier, \"The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets,\" PLoS ONE, vol. 10, no. 3, e0118432, 2015.",
    "[5] F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
    "[6] G. Lemaître, F. Nogueira and C. K. Aridas, \"Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning,\" Journal of Machine Learning Research, vol. 18, no. 17, pp. 1–5, 2017.",
    "[7] PaySim dataset, Kaggle: https://www.kaggle.com/datasets/ealaxi/paysim1",
    "Use of large language models: Claude (Anthropic) was used to help write and debug the analysis code and to draft parts of this report. All results were produced by running the code, and the authors reviewed and are responsible for the content.",
]:
    P(r)

# ---------------- Appendices ----------------
H("Appendix 1: Python Libraries and Code Excerpts")
P("Python 3, pandas, NumPy, scikit-learn 1.10 (LogisticRegression, RandomForestClassifier, StandardScaler, train_test_split, metrics), "
  "imbalanced-learn 0.14 (SMOTE, RandomUnderSampler), matplotlib. The full code is fraud_pipeline.py.")
code = '''# Stratified 60/20/20 split, scaler fitted on the training set only
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)
scaler = StandardScaler().fit(X_tr)
X_tr, X_va, X_te = scaler.transform(X_tr), scaler.transform(X_va), scaler.transform(X_te)

# Resampling on the training set only, 1:1 (1.0) or 7:3 (3/7 = 70% legit : 30% fraud)
Xs, ys = SMOTE(sampling_strategy=3/7, k_neighbors=5, random_state=42).fit_resample(X_tr, y_tr)

# Tuning on validation PR-AUC
for params in ParameterGrid(grid):
    m = make_model(params).fit(Xs, ys)
    ap = average_precision_score(y_va, m.predict_proba(X_va)[:, 1])

# Recall-first threshold on validation: highest precision with recall >= 0.851
p, r, t = precision_recall_curve(y_va, best_model.predict_proba(X_va)[:, 1])
ok = np.where(r[:-1] >= 0.851)[0]
threshold = t[ok[np.argmax(p[:-1][ok])]]'''
p = doc.add_paragraph(); run = p.add_run(code); run.font.name = "Courier New"; run.font.size = Pt(8.5)

H("Appendix 2: Division of Teamwork")
P("[To be completed by the team: list which member did each task (EDA, preprocessing, model code, experiments, figures, report "
  "sections, slides, video) and the dates and topics of project meetings.]")

os.makedirs(os.path.dirname(DST), exist_ok=True)
doc.save(DST)
print("saved", DST)
