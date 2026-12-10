"""
OASIS-1: comparing ML models for Alzheimer's disease classification
===================================================================
Put this script in the SAME FOLDER as your OASIS spreadsheet and the OASIS
discs (extracted folders, .zip or .tar.gz all work), then run:

    python oasis_project.py

It will, in order:
  1. find the cross-sectional spreadsheet and the MRI scans automatically
  2. extract 3D Haar-wavelet features from MRI sessions
  3. run Task 3: dementia by age group and gender
  4. compare models with PCA enabled, across multiple random seeds
  5. save per-seed and mean +/- standard deviation results in a separate folder

Models  : Logistic Regression, SVM (your own), KNN, Decision Tree, Random Forest
Metrics : Accuracy, Precision, Recall, F1, ROC AUC (5-fold CV per seed + hold-out)

Options:
    --folder PATH   where the data lives (default: the folder of this script)
    --output-folder root results folder (default: Oasis_results)
    --seeds N ...   seeds to use (default: 42 123 2024; provide at least two)
    --rebuild       re-extract cached wavelet features
    --no-age        drop Age from the features (tests the age confound)

Requires: numpy pandas scipy scikit-learn matplotlib openpyxl
"""
import argparse
import re
import struct
import tarfile
import warnings
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.svm import SVC
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

DEFAULT_SEEDS = (42, 123, 2024)
# MMSE is deliberately excluded: it is a cognitive test tied directly to the
# diagnosis, so using it would leak the answer.
TABULAR = ["M/F", "Age", "eTIV", "nWBV", "ASF"]
SEVERITY_NAMES = ["CDR 0", "CDR 0.5", "CDR >=1"]
BINARY_NAMES = ["Nondemented", "Demented"]
ID_RE = re.compile(r"(OAS1_\d{4}_MR\d+)")
ANALYZE_DTYPES = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8"}
WAVELET_COLS = [
    f"wavelet_L{level}_{band}_log_energy"
    for level in (1, 2)
    for band in ("LLH", "LHL", "LHH", "HLL", "HLH", "HHL", "HHH")
]
METRIC_COLS = ["Accuracy", "Precision", "Recall", "F1", "ROC AUC"]


def make_models(seed):
    def pipe(model):
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            PCA(n_components=0.95, svd_solver="full"),
            model,
        )

    return {
        "Logistic Regression": pipe(LogisticRegression(max_iter=1000)),
        "SVM (sklearn, linear)": pipe(SVC(kernel="linear", C=0.25, probability=True, random_state=seed)),
        "SVM (sklearn, RBF)":    pipe(SVC(kernel="rbf", C=1.0, probability=True, random_state=seed)),
        "KNN (k=5)": pipe(KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": pipe(DecisionTreeClassifier(max_depth=4, random_state=seed)),
        "Random Forest": pipe(RandomForestClassifier(n_estimators=300, random_state=seed)),
    }


# ==========================================================================
# 2. Finding the data + extracting image features
# ==========================================================================
def find_spreadsheet(base):
    exts = {".xlsx", ".xls", ".csv"}
    for finder in (base.glob, base.rglob):          # top level first, then deeper
        hits = [p for p in finder("*") if p.suffix.lower() in exts
                and "cross" in p.name.lower() and "reliab" not in p.name.lower()
                and "image_features" not in p.name.lower()
                and "oasis_results" not in str(p)]
        if hits:
            return sorted(hits)[0]
    raise SystemExit(f"Could not find the OASIS cross-sectional spreadsheet in {base}.\n"
                     "Its file name should contain 'cross-sectional' (.xlsx / .xls / .csv).")


def parse_analyze(hdr, img):
    """Minimal Analyze 7.5 reader from raw bytes (OASIS files are big-endian)."""
    end = ">" if struct.unpack(">i", hdr[:4])[0] == 348 else "<"
    ndim = struct.unpack(end + "h", hdr[40:42])[0]
    dims = struct.unpack(end + "8h", hdr[40:56])[1:1 + ndim]
    code = struct.unpack(end + "h", hdr[70:72])[0]
    data = np.frombuffer(img, dtype=np.dtype(end + ANALYZE_DTYPES[code]))
    return data.reshape(dims, order="F").squeeze()


def iter_mri_volumes(base):
    """Yield (session_id, header, image) for masked MRI volumes in folders or archives."""
    seen = set()

    def new(name):
        match = ID_RE.search(name)
        if match and match.group(1) not in seen:
            seen.add(match.group(1))
            return match.group(1)
        return None

    for hdr in sorted(base.rglob("*masked_gfc.hdr")):
        sid = new(str(hdr))
        if sid and hdr.with_suffix(".img").exists():
            yield sid, hdr.read_bytes(), hdr.with_suffix(".img").read_bytes()

    for archive in sorted(base.rglob("*.zip")):
        try:
            with zipfile.ZipFile(archive) as zf:
                names = set(zf.namelist())
                for name in sorted(names):
                    if (name.lower().endswith("masked_gfc.hdr")
                            and name[:-4] + ".img" in names):
                        sid = new(name)
                        if sid:
                            yield sid, zf.read(name), zf.read(name[:-4] + ".img")
        except zipfile.BadZipFile:
            print(f"  (skipping unreadable zip: {archive.name})")

    archives = sorted(
        set(base.rglob("*.tar.gz")) | set(base.rglob("*.tgz")) | set(base.rglob("*.tar"))
    )
    for archive in archives:
        pending = {}
        with tarfile.open(archive) as tf:
            for member in tf:
                name = member.name
                lower_name = name.lower()
                if not (member.isfile() and "masked_gfc" in lower_name
                        and lower_name.endswith((".hdr", ".img"))):
                    continue
                session_match = ID_RE.search(name)
                if session_match and session_match.group(1) in seen:
                    continue
                key, extension = name[:-4], name[-4:]
                stream = tf.extractfile(member)
                if stream is None:
                    continue
                pending.setdefault(key, {})[extension] = stream.read()
                if len(pending[key]) == 2:
                    sid = new(key)
                    parts = pending.pop(key)
                    if sid:
                        yield sid, parts[".hdr"], parts[".img"]


def _haar_dwt3(volume):
    """Compute one separable 3D Haar wavelet decomposition level."""
    coefficients = {"": volume}
    scale = np.float32(1 / np.sqrt(2))
    for axis in range(3):
        next_level = {}
        for prefix, values in coefficients.items():
            end = values.shape[axis] - values.shape[axis] % 2
            even_slice = [slice(None)] * 3
            odd_slice = [slice(None)] * 3
            even_slice[axis] = slice(0, end, 2)
            odd_slice[axis] = slice(1, end, 2)
            even = values[tuple(even_slice)]
            odd = values[tuple(odd_slice)]
            next_level[prefix + "L"] = (even + odd) * scale
            next_level[prefix + "H"] = (even - odd) * scale
        coefficients = next_level
    return coefficients


def wavelet_features(volume):
    """Extract 14 log-energy features from two levels of 3D Haar detail bands."""
    current = np.nan_to_num(np.asarray(volume, dtype=np.float32), copy=False)
    if current.ndim != 3:
        raise ValueError(f"Expected a 3D MRI volume; got shape {current.shape}")
    features = {}
    for level in (1, 2):
        bands = _haar_dwt3(current)
        approximation = bands.pop("LLL")
        for band, values in bands.items():
            mean_energy = np.mean(values * values, dtype=np.float64)
            features[f"wavelet_L{level}_{band}_log_energy"] = float(
                np.log1p(mean_energy)
            )
        current = approximation
    return features


def build_wavelet_features(base, cache, rebuild=False):
    if cache.exists() and not rebuild:
        print(f"Using cached wavelet features: {cache.name} (use --rebuild to redo)")
        return pd.read_csv(cache)
    print("Extracting 3D Haar wavelet features from masked MRI volumes...")
    rows = []
    for index, (sid, hdr, img) in enumerate(iter_mri_volumes(base), start=1):
        volume = parse_analyze(hdr, img)
        rows.append({"ID": sid, **wavelet_features(volume)})
        if index % 25 == 0:
            print(f"  processed {index} MRI sessions")
    if not rows:
        raise FileNotFoundError(
            f"No *_masked_gfc MRI volumes found under {base}; wavelet features are required."
        )
    out = pd.DataFrame(rows)
    out.to_csv(cache, index=False)
    print(f"  saved {len(out)} sessions to {cache.name}")
    return out


def load_data(sheet, wavelet):
    df = pd.read_excel(sheet) if sheet.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(sheet)
    df = df.dropna(subset=["CDR"]).copy()           # only subjects with a diagnosis
    df["M/F"] = (df["M/F"].astype(str).str.strip().str.upper() == "M").astype(int)
    n0 = len(df)
    df = df.merge(wavelet, on="ID", how="inner", validate="one_to_one")
    print(f"Matched {len(df)} of {n0} labelled subjects to wavelet MRI features")
    if df.empty:
        raise ValueError("No diagnosed subjects matched the extracted MRI features")
    df["demented"] = (df["CDR"] > 0).astype(int)                                # binary target
    df["severity"] = np.select([df["CDR"] == 0, df["CDR"] == 0.5], [0, 1], 2)   # 0 / 1 / 2
    return df


# ==========================================================================
# 3. Metrics + cross-validation
# ==========================================================================
def compute_metrics(y_true, y_pred, proba, classes):
    binary = len(classes) == 2
    kw = dict(average="binary" if binary else "macro", zero_division=0)
    auc = (roc_auc_score(y_true, proba[:, 1]) if binary else
           roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=classes))
    return {"Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, **kw),
            "Recall": recall_score(y_true, y_pred, **kw),
            "F1": f1_score(y_true, y_pred, **kw), "ROC AUC": auc}


def cross_validate_models(models, X, y, seed, n_splits=5):
    classes = np.unique(y)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []
    for name, model in models.items():
        for tr, te in cv.split(X, y):
            m = clone(model).fit(X[tr], y[tr])
            rows.append({"Model": name, **compute_metrics(
                y[te], m.predict(X[te]), m.predict_proba(X[te]), classes)})
    g = pd.DataFrame(rows).groupby("Model", sort=False)
    return g[METRIC_COLS].mean()


def plot_seed_cv_comparison(seed_rows, model_names, feature_names, seed, path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for row_index, task in enumerate(("binary", "severity")):
        task_rows = seed_rows[seed_rows["Task"] == task]
        for col_index, metric in enumerate(("CV_Accuracy", "CV_ROC AUC")):
            values = task_rows.pivot(
                index="Model", columns="Features", values=metric
            )
            values = values.reindex(index=model_names, columns=feature_names)
            values.plot.bar(
                ax=axes[row_index, col_index],
                rot=25,
                ylim=(0, 1.05),
                title=f"{task.title()} CV {metric.removeprefix('CV_')}",
            )
            axes[row_index, col_index].set_ylabel("Score")
            axes[row_index, col_index].legend(
                title="Features", fontsize=7, loc="best"
            )
    fig.suptitle(f"Cross-validation comparison — seed {seed}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ==========================================================================
# 4. Hold-out evaluation
# ==========================================================================
def holdout_metrics(models, X, y, class_names, seed, tag, output_dir=None):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                              random_state=seed, stratify=y)
    classes = np.unique(y)
    scores = {}
    fitted_models = {}
    if output_dir is not None:
        fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 4))
    for name, model in models.items():
        fitted = clone(model).fit(X_tr, y_tr)
        fitted_models[name] = fitted
        scores[name] = compute_metrics(
            y_te,
            fitted.predict(X_te),
            fitted.predict_proba(X_te),
            classes,
        )
        if output_dir is not None:
            ax = axes[list(models).index(name)]
            ConfusionMatrixDisplay.from_predictions(
                y_te,
                fitted.predict(X_te),
                display_labels=class_names,
                ax=ax,
                colorbar=False,
                cmap="Blues",
            )
            ax.set_title(name, fontsize=9)
            ax.tick_params(axis="x", labelrotation=25)

    if output_dir is not None:
        fig.tight_layout()
        fig.savefig(output_dir / f"{tag}_confusion_matrices.png", dpi=150)
        plt.close(fig)
        if len(class_names) == 2:
            fig, ax = plt.subplots(figsize=(6, 5))
            for name, fitted in fitted_models.items():
                probabilities = fitted.predict_proba(X_te)[:, 1]
                fpr, tpr, _ = roc_curve(y_te, probabilities)
                ax.plot(
                    fpr,
                    tpr,
                    label=f"{name} (AUC={roc_auc_score(y_te, probabilities):.2f})",
                )
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
            ax.set_title(f"ROC curves — {tag}")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(output_dir / f"{tag}_roc_curves.png", dpi=150)
            plt.close(fig)
    return scores


# ==========================================================================
# 5. Task 3: age group and gender
# ==========================================================================
def demographic_analysis(df, out):
    df = df.copy()
    df["Age group"] = pd.cut(df["Age"], [0, 59, 69, 79, 89, 120],
                             labels=["<60", "60s", "70s", "80s", "90+"])
    df["Sex"] = df["M/F"].map({1: "Male", 0: "Female"})
    by_sex = df.groupby("Sex").agg(n=("demented", "size"), demented=("demented", "sum"),
                                   prevalence=("demented", "mean")).round(3)
    by_age = df.groupby("Age group", observed=True).agg(
        n=("demented", "size"), demented=("demented", "sum"),
        prevalence=("demented", "mean")).round(3)
    sev = pd.crosstab(df["Sex"], df["severity"].map(dict(enumerate(SEVERITY_NAMES))))
    p_sex = chi2_contingency(pd.crosstab(df["Sex"], df["demented"]))[1]
    p_age = chi2_contingency(pd.crosstab(df["Age group"], df["demented"]))[1]
    text = (f"DEMENTIA BY GENDER\n{by_sex}\n  chi-square p-value = {p_sex:.4f}\n\n"
            f"DEMENTIA BY AGE GROUP\n{by_age}\n  chi-square p-value = {p_age:.4f}\n\n"
            f"SEVERITY BY GENDER (counts)\n{sev}\n")
    (out / "demographic_analysis.txt").write_text(text)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    by_age["prevalence"].plot.bar(
        ax=axes[0], rot=0, color="tab:red", ylim=(0, 1),
        title="Dementia prevalence by age group",
    )
    by_sex["prevalence"].plot.bar(
        ax=axes[1], rot=0, color="tab:blue", ylim=(0, 1),
        title="Dementia prevalence by sex",
    )
    fig.tight_layout()
    fig.savefig(out / "demographics.png", dpi=150)
    plt.close(fig)
    return text


# ==========================================================================
# 6. Main
# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=None, help="folder with the spreadsheet and discs")
    ap.add_argument("--output-folder", default="Oasis_results",
                    help="results folder, relative to --folder unless absolute")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS),
                    help="random seeds (default: 42 123 2024; at least two unique values)")
    ap.add_argument("--rebuild", action="store_true",
                    help="re-extract wavelet image features")
    ap.add_argument("--no-age", action="store_true", help="drop Age from features")
    ap.add_argument("--quick", action="store_true", help="use 3-fold CV instead of 5-fold")
    args = ap.parse_args()
    if len(set(args.seeds)) < 2:
        ap.error("Provide at least two unique seeds to calculate across-seed standard deviation")
    warnings.filterwarnings("ignore")

    base = Path(args.folder) if args.folder else Path(__file__).resolve().parent
    out_arg = Path(args.output_folder)
    out = out_arg if out_arg.is_absolute() else base / out_arg
    out.mkdir(parents=True, exist_ok=True)
    print(f"Data folder: {base}")
    print(f"Output folder: {out}")
    print(f"Seeds for this run: {args.seeds}")
    print("Seeds control shuffled CV folds and randomized estimators; their values "
          "are arbitrary, not model parameters.")

    sheet = find_spreadsheet(base)
    print(f"Spreadsheet: {sheet.name}")
    wavelet = build_wavelet_features(base, out / "wavelet_features.csv", args.rebuild)
    df = load_data(sheet, wavelet)

    tabular = [f for f in TABULAR if not (args.no_age and f == "Age")]
    feature_sets = {"tabular": tabular}
    missing_wavelet_cols = [col for col in WAVELET_COLS if col not in df.columns]
    if missing_wavelet_cols:
        raise ValueError(
            f"The matched MRI data is missing wavelet features: {missing_wavelet_cols}"
        )
    wavelet_cols = WAVELET_COLS
    feature_sets["image_wavelet"] = wavelet_cols
    feature_sets["tabular_plus_image_wavelet"] = tabular + wavelet_cols

    print(f"\nSubjects with a CDR label: {len(df)}")
    cdr_counts = (
        df["CDR"].value_counts().sort_index().rename_axis("CDR").to_frame("Count")
    )
    cdr_counts_text = cdr_counts.to_string()
    print(f"CDR counts:\n{cdr_counts_text}")
    (out / "cdr_counts.txt").write_text(cdr_counts_text + "\n")
    print("\n=== TASK 3: age group / gender analysis ===")
    print(demographic_analysis(df, out))

    tasks = [
        ("binary", "demented", BINARY_NAMES),
        ("severity", "severity", SEVERITY_NAMES),
    ]
    n_splits = 3 if args.quick else 5
    per_seed_rows = []

    for seed in args.seeds:
        seed_out = out / f"Oasis_results_seed_{seed}"
        seed_out.mkdir(parents=True, exist_ok=True)
        print(f"\n========== SEED {seed} ==========")
        pca_label = "ON"
        models = make_models(seed)
        for fs_name, cols in feature_sets.items():
            X = df[cols].astype(float).values
            for tag, target_col, class_names in tasks:
                y = df[target_col].values
                print(f"\n--- Seed={seed} | Task={tag} | Features={fs_name} "
                      f"({len(cols)}) | PCA={pca_label} ---")
                classes, counts = np.unique(y, return_counts=True)
                majority_class = classes[np.argmax(counts)]
                baseline_predictions = np.full(y.shape, majority_class)
                baseline_recall = recall_score(
                    y,
                    baseline_predictions,
                    average="binary" if len(classes) == 2 else "macro",
                    zero_division=0,
                )
                print(f"Majority-class baseline recall: {baseline_recall:.3f}")
                means = cross_validate_models(models, X, y, seed, n_splits)
                make_plots = fs_name == "tabular_plus_image_wavelet"
                holdout = holdout_metrics(
                    models,
                    X,
                    y,
                    class_names,
                    seed,
                    f"{tag}_tabular_plus_image_wavelet_seed-{seed}",
                    seed_out if make_plots else None,
                )
                cv_table = means.round(3).to_string()
                print(cv_table, "\n")
                (seed_out / f"{tag}_{fs_name}_cv_metrics.txt").write_text(
                    f"Seed: {seed}\nTask: {tag}\nFeatures: {fs_name}\n\n"
                    f"{cv_table}\n"
                )
                for model_name, scores in means.iterrows():
                    per_seed_rows.append({
                        "Seed": seed,
                        "Task": tag,
                        "Features": fs_name,
                        "PCA": pca_label,
                        "Model": model_name,
                        **{f"CV_{name}": value for name, value in scores.items()},
                        **{
                            f"Holdout_{name}": value
                            for name, value in holdout[model_name].items()
                        },
                    })
        seed_results = pd.DataFrame(
            [row for row in per_seed_rows if row["Seed"] == seed]
        )
        seed_results.to_csv(seed_out / "results.csv", index=False)
        plot_seed_cv_comparison(
            seed_results,
            list(models),
            list(feature_sets),
            seed,
            seed_out / f"cv_feature_comparison_seed-{seed}.png",
        )

    per_seed = pd.DataFrame(per_seed_rows)
    group_cols = ["Task", "Features", "PCA", "Model"]
    result_metrics = [
        f"{evaluation}_{metric}"
        for evaluation in ("CV", "Holdout")
        for metric in METRIC_COLS
    ]
    summary = per_seed.groupby(group_cols)[result_metrics].agg(
        ["mean", "std"]
    ).reset_index()
    summary.columns = [
        "_".join(str(part) for part in column if part)
        if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    summary.to_csv(out / "mean_std_across_seeds.csv", index=False)

    config = (
        f"Seeds: {args.seeds}\n"
        f"Cross-validation: stratified {n_splits}-fold CV per seed\n"
        "Reported SD: sample standard deviation across seed-specific CV means\n"
        "Hold-out: one stratified 80/20 split per seed\n"
        "Majority-class baseline recall printed per task\n"
        "Image features: two-level 3D Haar transform on masked_gfc MRI intensity volumes\n"
        "Wavelet features: log1p mean-squared detail coefficients for 7 bands "
        "at each level\n"
        "PCA: always on; retains 95% variance and is fitted inside each CV "
        "training fold\n"
        "Each seed folder contains one CV/hold-out CSV, one CV metrics TXT per "
        "task/feature set, one CV comparison plot, and combined "
        "tabular-plus-image-wavelet hold-out confusion/ROC plots.\n"
        "Printed CDR counts, demographic tables, and the final across-seed "
        "summary are also saved as TXT files.\n"
        "Seed values are reproducibility controls, not tuned model parameters.\n"
    )
    (out / "run_config.txt").write_text(config)

    printable = summary.copy()
    for metric in result_metrics:
        printable[metric] = [
            f"{mean:.3f} +/- {std:.3f}"
            for mean, std in zip(
                printable[f"{metric}_mean"], printable[f"{metric}_std"]
            )
        ]
    print("\n=== RESULTS: mean +/- sample SD across seeds ===")
    summary_text = printable[group_cols + result_metrics].to_string(index=False)
    print(summary_text)
    (out / "mean_std_across_seeds.txt").write_text(summary_text + "\n")
    print(f"\nMean/std summary: {out / 'mean_std_across_seeds.csv'}")
    print(f"Text summary: {out / 'mean_std_across_seeds.txt'}")
    print(f"Per-seed CSVs: {out / 'Oasis_results_seed_x' / 'results.csv'}")
    print(f"Demographic analysis: {out / 'demographic_analysis.txt'}")
    print(f"All results saved in: {out}")

#Code is not gonna work without this part.
if __name__ == "__main__":
    main()

