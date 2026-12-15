import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"cnn": "Custom CNN (scratch)", "resnet": "ResNet-18 (fine-tuned)"} #Dictionary to hold mapping names to make them more readable in the output.


def load(model): #reads two files. m - the test resutls from the evaluate.py (handles accuraccy, paramaeter count, etc.) and h - the training histroy from train.py
    m = json.loads(Path(f"results/{model}_metrics.json").read_text())
    with open(f"results/{model}_history.csv", newline="") as f:
        h = list(csv.DictReader(f)) #this turns each csv row into a dictionary
    return m, h


def main():
    data = {k: load(k) for k in ("cnn", "resnet") if Path(f"results/{k}_metrics.json").exists()} #if both exists run both models, if only one exists, run that one. If neither exists, raise an error
    if not data:
        raise SystemExit("No results yet: run train.py and evaluate.py first.") #if the data doesnt exist, it stops with this message

    # build a table in markdown. 
    lines = ["| Metric | " + " | ".join(NAMES[k] for k in data) + " |",
             "|---|" + "---|" * len(data)] #helpful formating to make it cleaner and easier to read. 

    def row(label, fn): #helper function to make it easier to add rows to the table. It takes a label and a function that takes the model metrics and history and returns a string to display in the table.
        lines.append(f"| {label} | " + " | ".join(fn(m, h) for m, h in data.values()) + " |")


    # each row is a metric we want to display in the table. The function takes the model metrics (m) and history (h) then returns a string to display in the table.
    row("Parameters", lambda m, h: f"{m['parameters']:,}")
    row("Epochs trained (best)", lambda m, h: f"{len(h)} ({m['best_epoch']})")
    row("Avg. seconds / epoch", lambda m, h: f"{sum(float(r['seconds']) for r in h) / len(h):.0f}")
    row("Val macro-F1 (best)", lambda m, h: f"{m['val_macro_f1']:.4f}")
    row("Test accuracy", lambda m, h: f"{m['test_accuracy']:.4f}")
    row("Test macro-F1", lambda m, h: f"{m['test_macro_f1']:.4f}")
    row("Test errors", lambda m, h: f"{m['test_errors']} / {m['test_images']}")
    row("Inference ms / image", lambda m, h: f"{m['ms_per_image']}")
   
    Path("results/comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    #plot validation
    fig, ax = plt.subplots(figsize=(7, 4)) #create a blank chart
    for k, (m, h) in data.items(): #
        ax.plot([int(r["epoch"]) for r in h], [float(r["val_f1"]) for r in h], #draws lines for each model. x values epoch number and y values validation macro-f1 score. 
                marker="o", label=NAMES[k])
    ax.set(xlabel="epoch", ylabel="validation macro-F1", title="Validation macro-F1 per epoch") #axis labels and title
    ax.grid(alpha=0.3) # make everything easier to read by adding a grid to the background
    ax.legend() # adds the box showing which line is the CNN and which is ResNet. so we can tell the 2 lines apart
    fig.tight_layout() #trims extra whitespace and keeps axis labels from getting cut off. makes it pretty.
    fig.savefig("results/comparison_curves.png", dpi=150) #save it at 150 dots per inch so its sharp enough to read but not too big. 
    print("Wrote results/comparison.md and results/comparison_curves.png") #where filkes went and what they are. so we can find them later.


if __name__ == "__main__":
    main()
