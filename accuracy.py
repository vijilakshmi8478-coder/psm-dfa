class AccuracyEvaluator:

    def __init__(self, pta):
        self.pta = pta

    # -----------------------------------
    # Check whether a string is accepted
    # -----------------------------------
    def accepts(self, string):

        current = self.pta.initial_state

        for symbol in string:

            if symbol not in current.transitions:
                return False

            current = current.transitions[symbol]

        return current.is_accepting

    # -----------------------------------
    # Evaluation
    # -----------------------------------
    def evaluate(self, positive, negative):

        TP = 0
        TN = 0
        FP = 0
        FN = 0

        print("\n========== ACCURACY CHECK ==========\n")

        print("Positive Samples")

        for s in positive:

            result = self.accepts(s)

            print(f"{s:10} -> {'Accepted' if result else 'Rejected'}")

            if result:
                TP += 1
            else:
                FN += 1

        print("\nNegative Samples")

        for s in negative:

            result = self.accepts(s)

            print(f"{s:10} -> {'Accepted' if result else 'Rejected'}")

            if result:
                FP += 1
            else:
                TN += 1

        total = TP + TN + FP + FN

        accuracy = ((TP + TN) / total) * 100 if total > 0 else 0

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0

        recall = TP / (TP + FN) if (TP + FN) > 0 else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0
        )

        print("\n========== PERFORMANCE ==========")
        print(f"TP : {TP}")
        print(f"TN : {TN}")
        print(f"FP : {FP}")
        print(f"FN : {FN}")

        print(f"\nAccuracy  : {accuracy:.2f}%")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1 Score  : {f1:.4f}")

        return {
            "accuracy": round(accuracy, 2),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": TP,
            "tn": TN,
            "fp": FP,
            "fn": FN
        }
