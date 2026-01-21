# models/fused_cv.py
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, TensorDataset
from models.lstm import MultimodalPhysioLSTM, MultimodalPhysioCNN
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def run_fused_cv(k=5, epochs=40, batch_size=64):
    X0 = np.load("outputs/fused_class0.npy")
    X1 = np.load("outputs/fused_class1.npy")

    X = np.vstack([X0,X1])
    y = np.concatenate([np.zeros(len(X0)), np.ones(len(X1))])

    skf = StratifiedKFold(k, shuffle=True, random_state=42)
    all_p, all_gt = [], []

    for tr,va in skf.split(X,y):
        Xt,Xv,yt,yv = X[tr],X[va],y[tr],y[va]
        train_dl = DataLoader(TensorDataset(torch.tensor(Xt).float(), torch.tensor(yt).float()),
                              batch_size=batch_size, shuffle=True)
        val_dl = DataLoader(TensorDataset(torch.tensor(Xv).float(), torch.tensor(yv).float()),
                            batch_size=batch_size)

        #model = MultimodalPhysioLSTM(X.shape[1]).cuda()
        model = MultimodalPhysioCNN(X.shape[1]).cuda()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = torch.nn.BCELoss()

        for _ in range(epochs):
            for xb,yb in train_dl:
                #xb,yb = xb.unsqueeze(1).cuda(), yb.unsqueeze(1).cuda()
                xb = xb.view(xb.size(0), 1, -1).cuda()
                yb = yb.unsqueeze(1).cuda()

                loss = loss_fn(model(xb), yb)
                opt.zero_grad(); loss.backward(); opt.step()

        with torch.no_grad():
            for xb,yb in val_dl:
                #p = (model(xb.unsqueeze(1).cuda())>0.5).cpu().numpy().ravel()
                xb = xb.view(xb.size(0), 1, -1).cuda()
                yb = yb.unsqueeze(1).cuda()

                p = (model(xb.cuda())>0.5).cpu().numpy().ravel()
                all_p.extend(p); all_gt.extend(yb.cpu().numpy().ravel())

    print(classification_report(all_gt, all_p, target_names=["Normal","Stress"]))


def run_global_cv(k=5,epochs=40,batch_size=64):
    X = np.load("outputs/global_X.npy")
    y = np.load("outputs/global_y.npy")

    skf = StratifiedKFold(k,shuffle=True,random_state=42)
    all_p,all_gt = [],[]

    for tr,va in skf.split(X,y):
        Xt,Xv,yt,yv = X[tr],X[va],y[tr],y[va]
        train_dl = DataLoader(TensorDataset(torch.tensor(Xt).float(),torch.tensor(yt).float()),
                              batch_size=batch_size,shuffle=True)
        val_dl = DataLoader(TensorDataset(torch.tensor(Xv).float(),torch.tensor(yv).float()),
                            batch_size=batch_size)

        #model = MultimodalPhysioLSTM(X.shape[1]).cuda()
        model = MultimodalPhysioCNN(X.shape[1]).cuda()
        opt = torch.optim.Adam(model.parameters(),lr=1e-3)
        loss_fn = torch.nn.BCELoss()

        for _ in range(epochs):
            for xb,yb in train_dl:
                #xb,yb = xb.unsqueeze(1).cuda(), yb.unsqueeze(1).cuda()
                xb = xb.view(xb.size(0), 1, -1).cuda()
                yb = yb.unsqueeze(1).cuda()

                loss = loss_fn(model(xb),yb)
                opt.zero_grad(); loss.backward(); opt.step()

        with torch.no_grad():
            for xb,yb in val_dl:
                #p = (model(xb.unsqueeze(1).cuda())>0.5).cpu().numpy().ravel()
                xb = xb.view(xb.size(0), 1, -1).cuda()
                yb = yb.unsqueeze(1).cuda()

                p = (model(xb.cuda())>0.5).cpu().numpy().ravel()
                all_p.extend(p); all_gt.extend(yb.cpu().numpy().ravel())

    print("\n====== NO SEGMENTATION BASELINE ======")
    print(classification_report(all_gt,all_p,target_names=["Normal","Stress"]))


def run_rf_cv(k=5):
    X0 = np.load("outputs/fused_class0_neuro.npy")
    X1 = np.load("outputs/fused_class1_neuro.npy")

    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(len(X0)), np.ones(len(X1))])

    skf = StratifiedKFold(k, shuffle=True, random_state=42)
    all_p, all_gt = [], []

    for tr, va in skf.split(X, y):

        clf = RandomForestClassifier(n_estimators=300, max_depth=10, class_weight='balanced', random_state=42)
        clf.fit(X[tr], y[tr])
        p = clf.predict(X[va])
        all_p.extend(p); all_gt.extend(y[va])


    print("\n====Random Forest Classifier on Neuro Features====")
    print(classification_report(all_gt, all_p, target_names=["Normal", "Stress"]))


def run_xgb_cv(k=5):
    X0 = np.load("outputs/fused_class0_neuro.npy")
    X1 = np.load("outputs/fused_class1_neuro.npy")

    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(len(X0)), np.ones(len(X1))])

    skf = StratifiedKFold(k, shuffle=True, random_state=42)
    all_p, all_gt = [], []

    for tr, va in skf.split(X, y):

        clf = XGBClassifier(n_estimators=300, max_depth=6, learning_rate = 0.05, subsample=0.8, colsample_bytree=0.8, eval_metric='logloss')
        clf.fit(X[tr], y[tr])
        p = clf.predict(X[va])
        all_p.extend(p); all_gt.extend(y[va])


    print("\n====XGBoost Classifier on Neuro Features====")
    print(classification_report(all_gt, all_p, target_names=["Normal", "Stress"]))

# def run_per_modality_cv(modality, k=5):
#     X0 = np.load(f"outputs/{modality}_class0_neuro.npy")
#     X1 = np.load(f"outputs/{modality}_class1_neuro.npy")

#     X = np.vstack([X0, X1])
#     y = np.concatenate([np.zeros(len(X0)), np.ones(len(X1))])

#     skf = StratifiedKFold(k, shuffle=True, random_state=42)
#     preds, gts = [], []

#     for tr, va in skf.split(X, y):
#         clf = XGBClassifier(
#             n_estimators=300,
#             max_depth=5,
#             learning_rate=0.05,
#             subsample=0.8,
#             eval_metric="logloss"
#         )
#         clf.fit(X[tr], y[tr])
#         p = clf.predict(X[va])
#         preds.extend(p)
#         gts.extend(y[va])

#     print(f"\n====== {modality.upper()} STRESS CLASSIFIER ======")
#     print(classification_report(gts, preds, target_names=["Normal","Stress"]))



def run_per_modality_cv(modality, k=5, return_probs=False):
    X0 = np.load(f"outputs/{modality}_class0_neuro.npy")
    X1 = np.load(f"outputs/{modality}_class1_neuro.npy")

    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(len(X0)), np.ones(len(X1))])

    skf = StratifiedKFold(k, shuffle=True, random_state=42)

    all_probs, all_gt = [], []

    for tr, va in skf.split(X, y):
        clf = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            eval_metric="logloss"
        )
        clf.fit(X[tr], y[tr])

        probs = clf.predict_proba(X[va])[:,1]
        all_probs.extend(probs)
        all_gt.extend(y[va])

    if return_probs:
        return np.array(all_probs), np.array(all_gt)

    preds = (np.array(all_probs) > 0.5).astype(int)
    print(f"\n====== {modality.upper()} ======")
    print(classification_report(all_gt, preds, target_names=["Normal","Stress"]))


def run_late_fusion():
    ecg_p, y = run_per_modality_cv("ecg", return_probs=True)
    abd_p, _ = run_per_modality_cv("abd", return_probs=True)
    tho_p, _ = run_per_modality_cv("tho", return_probs=True)

    X = np.vstack([ecg_p, abd_p, tho_p]).T

    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    preds, gts = [], []

    for tr, va in skf.split(X, y):
        meta = LogisticRegression()
        meta.fit(X[tr], y[tr])
        preds.extend(meta.predict(X[va]))
        gts.extend(y[va])

    print("\n====== LATE FUSION RESULT ======")
    print(classification_report(gts, preds, target_names=["Normal","Stress"]))


def run_global_modality_cv(mod):
    X = np.load(f"outputs/{mod}_global_X_neuro.npy")
    y = np.load(f"outputs/{mod}_global_y_neuro.npy")

    skf = StratifiedKFold(5,shuffle=True,random_state=42)
    p_all,gt_all = [],[]

    for tr,va in skf.split(X,y):
        clf = XGBClassifier(
            n_estimators=300,max_depth=5,learning_rate=0.05,eval_metric="logloss")
        clf.fit(X[tr],y[tr])
        p_all.extend(clf.predict(X[va]))
        gt_all.extend(y[va])

    print(f"\n==== {mod.upper()} GLOBAL BASELINE ====")
    print(classification_report(gt_all,p_all,target_names=["Normal","Stress"]))


# def run_global_late_fusion():
#     probs, y = [], None
#     for mod in ["ecg","abd","tho"]:
#         X = np.load(f"outputs/{mod}_global_X_neuro.npy")
#         y = np.load(f"outputs/{mod}_global_y_neuro.npy")

#         skf = StratifiedKFold(5,shuffle=True,random_state=42)
#         mod_p = []

#         for tr,va in skf.split(X,y):
#             clf = XGBClassifier(n_estimators=300,eval_metric="logloss")
#             clf.fit(X[tr],y[tr])
#             mod_p.extend(clf.predict_proba(X[va])[:,1])

#         probs.append(mod_p)

#     Xf = np.vstack(probs).T

#     meta = LogisticRegression()
#     meta.fit(Xf,y)
#     p = meta.predict(Xf)

#     print("\n==== GLOBAL LATE FUSION ====")
#     print(classification_report(y,p,target_names=["Normal","Stress"]))


def run_global_late_fusion():
    probs = []
    y_all = None

    for mod in ["ecg", "abd", "tho"]:
        X = np.load(f"outputs/{mod}_global_X_neuro.npy")
        y = np.load(f"outputs/{mod}_global_y_neuro.npy")
        y_all = y  # same labels for all modalities

        # ----- class imbalance handling -----
        n_normal = np.sum(y == 0)
        n_stress = np.sum(y == 1)
        scale_pos_weight = n_normal / max(n_stress, 1)

        print(f"[INFO] {mod.upper()} scale_pos_weight = {scale_pos_weight:.2f}")

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        mod_probs = np.zeros(len(y))

        for tr, va in skf.split(X, y):
            clf = XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                scale_pos_weight=scale_pos_weight,
                random_state=42
            )

            clf.fit(X[tr], y[tr])
            mod_probs[va] = clf.predict_proba(X[va])[:, 1]

        probs.append(mod_probs)

    # -------- Late fusion (stacking) --------
    X_fused = np.vstack(probs).T  # shape: [N, num_modalities]

    meta = LogisticRegression(
        class_weight={0: 2.0, 1: 1.0},  # <-- IMPORTANT
        max_iter=1000
    )

    meta.fit(X_fused, y_all)

    # Optional threshold tuning
    p = (meta.predict_proba(X_fused)[:, 1] > 0.4).astype(int)

    print("\n==== GLOBAL LATE FUSION (CLASS-WEIGHTED) ====")
    print(classification_report(y_all, p, target_names=["Normal", "Stress"]))


    