import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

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
    args = parser.parse_args()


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
    boost_true_positive_feedback = 1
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
    print(
        f"mode=vanilla, s={args.s}, threshold={args.threshold}, seed={args.seed}, "
        f"clauses_per_class={args.clauses}, state_bits={args.number_of_state_bits}, "
        f"boost_true_positive_feedback={boost_true_positive_feedback}, "
        f"hierarchy={hierarchy}, append_negated={args.append_negated}"
    )

    best_f1 = -1.0
    best_epoch = 0
    best_test_predictions = None
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.fit(X_train, y_train)
        val_predictions = model.predict(X_val)
        score = f1_score(y_val, val_predictions, average="macro")
        print(f"epoch {epoch}: Validation_macro_f1= {score:.4f}")

        # Diagnostics: report training F1, validation AUC, and prediction counts each epoch
        if args.diagnostics:
            train_predictions = model.predict(X_train)
            train_f1 = f1_score(y_train, train_predictions, average="macro")
            # The library returns scores with shape (classes, examples).
            # A larger class-1 minus class-0 score favors a same-category pair.
            val_scores = np.asarray(model.score(X_val))
            if val_scores.shape != (2, len(y_val)):
                raise ValueError("Expected CUDA scores with shape (2, number of validation pairs).")
            margin = val_scores[1].astype(np.float64) - val_scores[0]
            val_auc = roc_auc_score(y_val, margin)
            counts = np.bincount(val_predictions.astype(int), minlength=2)
            print(
                f"  train_macro_f1={train_f1:.4f}, validation_roc_auc={val_auc:.4f}, "
                f"validation_predicted_0={counts[0]}, validation_predicted_1={counts[1]}"
            )

        # Model selection uses validation only. Test predictions are just stored
        # at the best-validation epoch
        if score > best_f1:
            best_f1 = score
            best_epoch = epoch
            best_test_predictions = model.predict(X_test)
            best_state = model.save()

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model checkpoint.")

    model.load(best_state)

    restored_predictions = model.predict(X_val)
    restored_f1 = f1_score(
        y_val,
        restored_predictions,
        average="macro",
    )
    if not np.isclose(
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

    print(f"best_epoch={best_epoch}")
    print(f"best_validation_macro_f1={best_f1:.4f}")
    print(f"test_accuracy={accuracy_score(y_test, best_test_predictions):.4f}")
    print(f"test_macro_f1={f1_score(y_test, best_test_predictions, average='macro'):.4f}")
    print(f"test_roc_auc={roc_auc_score(y_test, best_test_predictions):.4f}")
    print(confusion_matrix(y_test, best_test_predictions, labels=[0, 1]))

    feature_names = vectorizer.get_feature_names_out()
    visualize_clauses(
        model,
        feature_names,
        output_directory="clause_visualization_vtm",
        top_n=20,
    )


# Visualization
# Extract the learned literals from each HTM class and create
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

        if len(used_features) == 0:
            print(f"No included literals found for class {class_id}.")
            continue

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
            "Number of inclusions in learned clause components"
        )

        plt.ylabel(
            "Relational feature"
        )

        plt.title(
            f"Most frequently included HTM features - "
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
  
        heatmap_data = feature_usage[
            :,
            top_feature_ids,
        ]

        plt.figure(figsize=(14, 8))

        image = plt.imshow(
            heatmap_data,
            aspect="auto",
        )

        plt.colorbar(
            image,
            label="Number of hierarchy components including feature",
        )

        plt.xticks(
            np.arange(len(top_feature_labels)),
            top_feature_labels,
            rotation=90,
        )

        plt.yticks(
            np.arange(number_of_clauses),
            [
                f"Clause {clause_id}"
                for clause_id in range(number_of_clauses)
            ],
        )

        plt.xlabel(
            "Relational feature"
        )

        plt.ylabel(
            "Clause"
        )

        plt.title(
            f"HTM clause feature usage - "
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



if __name__ == "__main__":
    main()


# Run this:
# & $env:ComSpec /c 'call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=amd64 && "C:\Users\ayebe\AppData\Local\Python\pythoncore-3.14-64\python.exe" vanilla_TM.py