from config import (
    RAW_FAKE_PATH,
    RAW_TRUE_PATH,
    PROCESSED_DATA_PATH,
    MODEL_DIR,
    REPORTS_DIR,
    BEST_MODEL_PATH,
    BEST_VECTORIZER_PATH,
)

from data_loader import prepare_and_save_dataset
from preprocessing import apply_preprocessing_to_dataset, clean_text
from models import train_best_model_test_split, load_best_model_and_vectorizer
from evaluation import evaluate_all_models_and_save_reports


def print_menu() -> None:
    """Prints the main console menu."""
    print("\n===== Fake News Detection =====")
    print("1 - Prepare data")
    print("2 - Train models")
    print("3 - Show evaluation reports")
    print("4 - Enter text and get prediction")
    print("5 - Exit")


def handle_prepare_data() -> None:
    """
    Run data preparation pipeline:
    - load raw CSVs
    - combine and save processed dataset
    - clean text and add 'clean_text' column
    """
    try:
        prepare_and_save_dataset()
        apply_preprocessing_to_dataset()
        print(
            f"[OK] Processed and cleaned dataset saved to: {PROCESSED_DATA_PATH} "
            "(with column 'clean_text')"
        )
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        print(
            f"Please make sure raw files exist at:\n- {RAW_FAKE_PATH}\n- {RAW_TRUE_PATH}"
        )
    except Exception as e:
        print(f"[ERROR] Unexpected error during data preparation: {e}")


def handle_train_models() -> None:
    """Train several models, select the best one, and save it."""
    try:
        best_model, _, metrics = train_best_model_test_split()
        print("[OK] Training finished.")
        print(
            f"Best model test metrics: "
            f"Accuracy={metrics['accuracy']:.4f}, "
            f"F1-macro={metrics['f1_macro']:.4f}, "
            f"ROC-AUC={metrics['roc_auc']:.4f}"
        )
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        print("Please run '1 - Prepare data' first.")
    except Exception as e:
        print(f"[ERROR] Unexpected error during model training: {e}")


def handle_show_reports() -> None:
    """
    Evaluate all models, save confusion matrix, ROC curves and error analysis.
    """
    try:
        all_metrics = evaluate_all_models_and_save_reports()
        print("[OK] Evaluation finished. Metrics per model:")
        for name, m in all_metrics.items():
            print(
                f" - {name}: "
                f"Accuracy={m.get('accuracy', float('nan')):.4f}, "
                f"F1-macro={m.get('f1_macro', float('nan')):.4f}, "
                f"ROC-AUC={m.get('roc_auc', float('nan')):.4f}"
            )
        print(f"[INFO] Plots and reports saved to folder: {REPORTS_DIR}")
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        print("Please run '1 - Prepare data' first.")
    except Exception as e:
        print(f"[ERROR] Unexpected error during evaluation: {e}")


def handle_predict_text() -> None:
    """Ask user for text input and predict whether it's fake or real."""
    try:
        model, vectorizer = load_best_model_and_vectorizer()
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        print("Please train models first (menu option 2).")
        return
    except Exception as e:
        print(f"[ERROR] Unexpected error while loading model: {e}")
        return

    user_text = input("Enter news article text (or empty line to cancel): ").strip()
    if not user_text:
        print("No text entered. Returning to menu.")
        return

    cleaned = clean_text(user_text)
    X = vectorizer.transform([cleaned])
    pred = model.predict(X)[0]

    label_str = "FAKE" if pred == 1 else "REAL"

    print(f"Predicted label: {label_str} (0=REAL, 1=FAKE, predicted={pred})")


def main() -> None:
    """Entry point with interactive console menu."""
    while True:
        print_menu()
        choice = input("Select option (1-5): ").strip()

        if choice == "1":
            handle_prepare_data()
        elif choice == "2":
            handle_train_models()
        elif choice == "3":
            handle_show_reports()
        elif choice == "4":
            handle_predict_text()
        elif choice == "5":
            print("Exiting... Bye!")
            break
        else:
            print("Invalid choice. Please select from 1 to 5.")


if __name__ == "__main__":
    main()


