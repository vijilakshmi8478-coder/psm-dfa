def load_dataset(filename):

    positive = []
    negative = []

    with open(filename, "r") as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            string, label = line.split("\t")

            if label.upper() == "TRUE":
                positive.append(string)
            else:
                negative.append(string)

    return positive, negative
