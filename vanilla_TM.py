import argparse
import csv
import math
import pickle
import re
import json
import subprocess
import sys
from datetime import datetime, timezone
from time import perf_counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse

import PyHierarchicalTsetlinMachineCUDA.tm as tm
from PyHierarchicalTsetlinMachineCUDA.tm import MultiClassTsetlinMachine
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score



def to_dense(x, dtype=np.uint32):
    """Convert sparse/dense input to a dense array of the given dtype."""
    if sparse.issparse(x):
        x = x.toarray()
    return np.asarray(x).astype(dtype)


def to_labels(y, dtype=np.uint32):
    """Convert labels (possibly sparse / 2D) to a dense 1D array."""
    if sparse.issparse(y):
        y = y.toarray()
    return np.asarray(y).ravel().astype(dtype)


def score_margin(model, X):
    scores = np.asarray(model.score(X), dtype=np.float64)
    if scores.shape != (2, len(X)):
        raise ValueError("Expected CUDA scores of shape (2, number of pairs)")
    return scores[1] - scores[0]


def main():
    parser = argparse.ArgumentParser(description="Vanilla Tsetlin Machine (hierarchical CUDA library)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--clauses", type=int, default=256, help="Number of clauses per class")
    parser.add_argument("--threshold", "--T", dest="threshold", type=int, default=32)
    parser.add_argument("--s", type=float, default=1.0)
    parser.add_argument("--number-of-state-bits", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--append-negated", action="store_true", help="Include negated features")
    parser.add_argument("--binary-inference", action="store_true")
    parser.add_argument("--constant-update-p", action="store_true")
    parser.add_argument("--and-group-normalization", action="store_true")
    parser.add_argument("--no-clipping", action="store_true")
    parser.add_argument("--diagnostics", action="store_true", help="Report training F1, validation AUC, and prediction counts each epoch")
    parser.add_argument("--boost-true-positive-feedback", type=int, choices=(0, 1), default=0)
    parser.add_argument("--output-root", default="vtm_parameter_search")
    parser.add_argument("--experiment", default="vanilla")
    parser.add_argument("--sweep", action="store_true", help="Run the 11 fixed VTM configurations")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--render", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.sweep:
        sweep(args)
        return
    if args.worker:
        train(args, args.worker, lambda msg: print(msg, flush=True))
        return
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.experiment):
        parser.error("Use letters, digits, underscores or hyphens in the experiment name")
    if min(args.epochs, args.threshold, args.clauses, args.number_of_state_bits) < 1:
        parser.error("Epochs, threshold, clauses and state bits must be positive")
    if not math.isfinite(args.s) or args.s < 1:
        parser.error("Specificity must be finite and at least 1")
    root = Path(args.output_root)
    run = root / (args.experiment + datetime.now(timezone.utc).strftime("_%Y%m%dT%H%M%S%fZ"))
    run.mkdir(parents=True)
    print(f"Run directory: {run.resolve()}")

    with (run / "training.log").open("w", encoding="utf8") as log:
        def report(message):
            print(message, flush=True)
            print(message, file=log, flush=True)
        report(str(vars(args)))
        train(args, run, report)


def sweep(args):
    configs = [
        ("baseline", 256, 32, 1, True, 0),
        ("threshold16", 256, 16, 1, True, 0),
        ("threshold64", 256, 64, 1, True, 0),
        ("threshold128", 256, 128, 1, True, 0),
        ("s1_1", 256, 32, 1.1, True, 0),
        ("s1_5", 256, 32, 1.5, True, 0),
        ("s2", 256, 32, 2, True, 0),
        ("clauses128", 128, 32, 1, True, 0),
        ("clauses512", 512, 32, 1, True, 0),
        ("no_negation", 256, 32, 1, False, 0),
        ("boosted", 256, 32, 1, True, 1),
    ]
    run = args.resume or Path(args.output_root) / datetime.now(timezone.utc).strftime("sweep_%Y%m%dT%H%M%SZ")
    run.mkdir(parents=True, exist_ok=bool(args.resume))
    print(run.resolve(), flush=True)
    commands = {}
    for name, clauses, threshold, specificity, negated, boost in configs:
        cmd = [sys.executable, "-u", __file__, "--worker", str(run), "--experiment", name,
               "--epochs", str(args.epochs), "--clauses", str(clauses), "--threshold", str(threshold),
               "--s", str(specificity), "--boost-true-positive-feedback", str(boost), "--seed", str(args.seed)]
        if negated:
            cmd.append("--append-negated")
        commands[name] = cmd
    path = run / "results.csv"
    rows = []
    if path.exists():
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if any(int(r["epochs"]) != args.epochs or int(r["seed"]) != args.seed for r in rows):
            raise ValueError("Resume with the original epochs and seed")
    for name, cmd in commands.items():
        if not any(r["experiment"] == name for r in rows):
            print(name, flush=True)
            subprocess.run(cmd, check=True)
    with (run / "best.json").open() as f:
        winner = json.load(f)["experiment"]
    print("Selected", winner, flush=True)
    subprocess.run(commands[winner] + ["--render"], check=True)


def train(args, run, report):


    from pair_generation import (
        X_train_pairs,
        X_val_pairs,
        X_test_pairs,
        y_train_pairs,
        y_val_pairs,
        test_pair_labels,
        vectorizer,
    )

    X_train = to_dense(X_train_pairs)
    X_val = to_dense(X_val_pairs)
    X_test = to_dense(X_test_pairs)
    y_train = to_labels(y_train_pairs)
    y_val = to_labels(y_val_pairs)
    y_test = to_labels(test_pair_labels)
    features = X_train.shape[1]

    # Vanilla TM: one AND group over all features, then a single AND group of size 1
    hierarchy = (
        (tm.AND_GROUP, features),
        (tm.AND_GROUP, 1),
    )

    np.random.seed(args.seed)
    boost_true_positive_feedback = args.boost_true_positive_feedback
    model = MultiClassTsetlinMachine(
        args.clauses,
        args.threshold,
        args.s,
        binary_inference=args.binary_inference,
        constant_update_p=args.constant_update_p,
        and_group_normalization=args.and_group_normalization,
        seed=args.seed,
        number_of_state_bits=args.number_of_state_bits,
        boost_true_positive_feedback=boost_true_positive_feedback,
        no_clipping=args.no_clipping,
        append_negated=args.append_negated,
        hierarchy_structure=hierarchy,
    )
    report(
        f"mode=vanilla, s={args.s}, threshold={args.threshold}, seed={args.seed}, "
        f"clauses_per_class={args.clauses}, state_bits={args.number_of_state_bits}, "
        f"boost_true_positive_feedback={boost_true_positive_feedback}, "
        f"hierarchy={hierarchy}, append_negated={args.append_negated}"
    )

    if args.render:
        model.load(pickle.loads((run / "best.pkl").read_bytes()))
        names = np.load(run / "vocabulary.npy")
        if not np.array_equal(names, vectorizer.get_feature_names_out()):
            raise ValueError("Vocabulary changed")
        visualize_clauses(model, names, run / "clause_visualizations")
        return

    best_f1 = -1.0
    best_epoch = 0
    training_seconds = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        start = perf_counter()
        model.fit(X_train, y_train)
        training_seconds += perf_counter() - start
        val_predictions = model.predict(X_val)
        score = f1_score(y_val, val_predictions, average="macro")
        if not args.worker or epoch % 10 == 0:
            report(f"epoch {epoch}: Validation_macro_f1= {score:.4f}")

        # Diagnostics: report training F1, validation AUC, and prediction counts each epoch
        if args.diagnostics:
            train_predictions = model.predict(X_train)
            train_f1 = f1_score(y_train, train_predictions, average="macro")
            # The library returns scores with shape (classes, examples).
            # A larger class-1 minus class-0 score favors a same-category pair.
            margin = score_margin(model, X_val)
            val_auc = roc_auc_score(y_val, margin)
            counts = np.bincount(val_predictions.astype(int), minlength=2)
            report(
                f"  train_macro_f1={train_f1:.4f}, validation_roc_auc={val_auc:.4f}, "
                f"validation_predicted_0={counts[0]}, validation_predicted_1={counts[1]}"
            )

        if score > best_f1:
            best_f1 = score
            best_epoch = epoch
            best_state = pickle.dumps(model.save(), protocol=pickle.HIGHEST_PROTOCOL)
            best_predictions = val_predictions.copy()

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model checkpoint.")

    if not args.worker:
        (run / "best.pkl").write_bytes(best_state)
    model.load(pickle.loads(best_state))

    restored_predictions = model.predict(X_val)
    restored_f1 = f1_score(
        y_val,
        restored_predictions,
        average="macro",
    )
    if not np.array_equal(best_predictions, restored_predictions) or not np.isclose(
        restored_f1,
        best_f1,
        rtol=0,
        atol=1e-12,
    ):
        raise RuntimeError(
            "Checkpoint verification failed. "
            f"Expected validation macro F1 {best_f1:.8f}, "
            f"got {restored_f1:.8f}."
        )

    train_predictions = model.predict(X_train)
    train_f1 = f1_score(y_train, train_predictions, average="macro")

    test_predictions = model.predict(X_test)
    matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])
    metrics = dict(
        best_epoch=best_epoch,
        best_validation_accuracy=accuracy_score(y_val, restored_predictions),
        best_validation_macro_f1=restored_f1,
        train_accuracy=accuracy_score(y_train, train_predictions),
        train_macro_f1=train_f1,
        test_accuracy=accuracy_score(y_test, test_predictions),
        test_macro_f1=f1_score(y_test, test_predictions, average="macro"),
        test_roc_auc=roc_auc_score(y_test, score_margin(model, X_test)),
        training_seconds=training_seconds,
    )
    for key, value in metrics.items():
        report(f"{key}={value:.4f}" if key != "best_epoch" else f"{key}={value}")
    report(f"confusion_matrix:\n{matrix}")

    feature_names = vectorizer.get_feature_names_out()
    if args.worker:
        row = dict(experiment=args.experiment, epochs=args.epochs, seed=args.seed, clauses=args.clauses,
                   threshold=args.threshold, s=args.s, append_negated=args.append_negated,
                   boost=args.boost_true_positive_feedback, state_bits=args.number_of_state_bits,
                   features=features, **metrics, **dict(zip(("tn","fp","fn","tp"), map(int, matrix.ravel()))))
        for i, machine in enumerate(model.tms[j] for j in range(2)):
            literals = machine.get_literals()
            lengths = np.count_nonzero(literals, axis=(1, 2))
            prefix = f"class_{i}_"
            row[prefix+"empty_pct"] = 100 * np.mean(lengths == 0)
            row[prefix+"mean_literals"] = lengths.mean()
            row[prefix+"unique_literals"] = int(np.count_nonzero(np.any(literals, axis=(0,1))))
            neg = np.count_nonzero(literals[:,:,literals.shape[2]//2:]) if args.append_negated else 0
            row[prefix+"negated_pct"] = float(100 * neg / lengths.sum()) if lengths.sum() else None
        best = run / "best.json"
        if not best.exists() or best_f1 > json.loads(best.read_text())["best_validation_macro_f1"]:
            (run / "best.tmp").write_bytes(best_state)
            (run / "best.tmp").replace(run / "best.pkl")
            np.save(run / "vocabulary.npy", feature_names.astype(str))
            best.write_text(json.dumps(row, indent=2, default=float))
        with (run / "results.csv").open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        return
    np.save(run / "vocabulary.npy", feature_names.astype(str))
    stats = visualize_clauses(model, feature_names, run / "clause_visualizations")
    report(str(stats))
    result = dict(run=run.name, **vars(args), features=features, **metrics,
                  **dict(zip(("tn", "fp", "fn", "tp"), matrix.ravel())), **stats)
    for path in (run / "results.csv", run.parent / "results.csv"):
        with path.open("a+", newline="", encoding="utf8") as file:
            file.seek(0)
            header = next(csv.reader(file), None)
            if header is not None and header != list(result):
                raise ValueError(f"Incompatible results columns in {path}")
            file.seek(0, 2)
            writer = csv.DictWriter(file, fieldnames=list(result))
            if header is None:
                writer.writeheader()
            writer.writerow(result)


# Visualization
# Extract the learned literals from each VTM class and create
# visualizations showing which relational features are used most often.
def relational_feature_name(feature_id, feature_names):
    vocabulary_size = len(feature_names)

    if feature_id >= 2 * vocabulary_size:
        return "NOT " + relational_feature_name(
            feature_id - 2 * vocabulary_size,
            feature_names,
        )

    if feature_id < vocabulary_size:
        return f"shared:{feature_names[feature_id]}"

    return f"different:{feature_names[feature_id - vocabulary_size]}"


def visualize_clauses(
    model,
    feature_names,
    output_directory="clause_visualization_vtm",
    top_n=20,
):
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    class_names = {
        0: "different_category",
        1: "same_category",
    }

    input_features = len(feature_names) * 2
    total_features = input_features * (2 if model.append_negated else 1)

    print()
    print("Creating clause visualizations...")

    stats = {}
    # MultiClassTsetlinMachine contains one Tsetlin Machine per class.
    for class_id, class_name in class_names.items():
        tm = model.tms[class_id]

        # Shape:
        # (number of clauses, number of hierarchy components, literals per component)
        literals = tm.get_literals()

        # Maps the literal positions in each hierarchy component
        # back to the original input feature indices.
        feature_map = tm.map_ta_id_to_feature_id()

        number_of_clauses = literals.shape[0]
        clause_weights = tm.save()["clause_weights"].reshape(-1)

        # Count how often every relational feature is included in each clause.
        feature_usage = np.zeros(
            (number_of_clauses, total_features),
            dtype=np.int64,
        )

        for clause_id in range(number_of_clauses):
            component_ids, literal_ids = np.nonzero(
                literals[clause_id]
            )

            mapped_features = feature_map[
                component_ids,
                literal_ids,
            ]
            # The backend maps both literal polarities to the same input feature.
            # Give negated literals their own columns in the summaries and plots.
            if tm.append_negated:
                mapped_features = mapped_features + (
                    literal_ids >= literals.shape[2] // 2
                ) * input_features

            np.add.at(
                feature_usage[clause_id],
                mapped_features,
                1,
            )

        # Sum usage over all clauses in this class.
        total_usage = feature_usage.sum(axis=0)

        # Keep only features that actually occur in learned clauses.
        used_features = np.flatnonzero(total_usage > 0)

        lengths = feature_usage.sum(axis=1)
        count = int(lengths.sum())
        prefix = f"class_{class_id}_"
        stats[prefix + "empty_pct"] = 100 * np.mean(lengths == 0)
        stats[prefix + "mean_literals"] = lengths.mean()
        stats[prefix + "unique_literals"] = len(used_features)
        stats[prefix + "negated_pct"] = (
            100 * total_usage[input_features:].sum() / count if count else None
        )

        if len(used_features) == 0:
            print(f"No included literals found for class {class_id}.")

        # Select the most frequently included relational features.
        sorted_features = used_features[
            np.argsort(total_usage[used_features])[::-1]
        ]

        top_feature_ids = sorted_features[:top_n]

        top_feature_labels = [
            relational_feature_name(
                feature_id,
                feature_names,
            )
            for feature_id in top_feature_ids
        ]

        top_feature_counts = total_usage[top_feature_ids]

        print()
        print(
            f"CLASS {class_id} - "
            f"{class_name.replace('_', ' ').title()}"
        )

        for feature, count in zip(
            top_feature_labels[:10],
            top_feature_counts[:10],
        ):
            print(
                f"{feature}: {count} inclusions"
            )

        feature_csv_path = (
            output_path
            / f"class_{class_id}_feature_usage.csv"
        )
        with feature_csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["feature", "total_inclusions"])
            for feature_id in sorted_features:
                writer.writerow([
                    relational_feature_name(
                        feature_id,
                        feature_names,
                    ),
                    int(total_usage[feature_id]),
                ])

        clause_csv_path = (
            output_path
            / f"class_{class_id}_clause_summary.csv"
        )
        with clause_csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow([
                "clause",
                "clause_weight",
                "total_literal_inclusions",
                "top_features",
            ])
            for clause_id in range(number_of_clauses):
                clause_usage = feature_usage[clause_id]
                clause_features = np.flatnonzero(clause_usage > 0)
                clause_features = clause_features[
                    np.argsort(clause_usage[clause_features])[::-1]
                ]
                clause_top_features = [
                    f"{relational_feature_name(feature_id, feature_names)} "
                    f"({clause_usage[feature_id]})"
                    for feature_id in clause_features[:10]
                ]
                writer.writerow([
                    clause_id,
                    int(clause_weights[clause_id]),
                    int(clause_usage.sum()),
                    "; ".join(clause_top_features),
                ])

        if not len(used_features):
            continue

        # Bar chart:
        # most frequently included relational features
        # ---------------------------------------------------------
        plt.figure(figsize=(10, 8))

        # Reverse the order so the largest feature appears at the top.
        plt.barh(
            top_feature_labels[::-1],
            top_feature_counts[::-1],
        )

        plt.xlabel(
            "Number of clauses including the literal"
        )

        plt.ylabel(
            "Relational feature"
        )

        plt.title(
            f"Most frequently included VTM literals - "
            f"Class {class_id} "
            f"({class_name.replace('_', ' ')})"
        )

        plt.tight_layout()

        bar_chart_path = (
            output_path
            / f"class_{class_id}_top_features.png"
        )

        plt.savefig(
            bar_chart_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        # Heatmap shows how the top features are distributed across clauses
  
        heatmap_data = feature_usage[:, top_feature_ids] > 0

        plt.figure(figsize=(14, 8))

        image = plt.imshow(
            heatmap_data,
            aspect="auto",
            interpolation="nearest",
            cmap=plt.get_cmap("viridis", 2),
            vmin=-0.5,
            vmax=1.5,
        )

        legend = plt.colorbar(
            image,
            ticks=[0, 1],
            label="Literal inclusion",
        )
        legend.set_ticklabels(["0 — Excluded", "1 — Included"])

        plt.xticks(
            np.arange(len(top_feature_labels)),
            top_feature_labels,
            rotation=90,
        )

        # Keep all rows visible while limiting the number of labels.
        tick_step = math.ceil(number_of_clauses / 16)
        plt.yticks(np.arange(0, number_of_clauses, tick_step))

        plt.xlabel(
            "Relational feature"
        )

        plt.ylabel(
            "Clause"
        )

        plt.title(
            f"VTM clause feature usage - "
            f"Class {class_id} "
            f"({class_name.replace('_', ' ')})"
        )

        plt.tight_layout()

        heatmap_path = (
            output_path
            / f"class_{class_id}_clause_heatmap.png"
        )

        plt.savefig(
            heatmap_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    print()
    print(
        f"Clause visualizations saved to: "
        f"{output_path.resolve()}"
    )



    return stats


if __name__ == "__main__":
    main()
