
import pandas as pd
import matplotlib.pyplot as plt

calibration = pd.read_csv(
    "dataset/processed/calibration_data.csv"
)

validation = pd.read_csv(
    "dataset/processed/calibration_validation.csv"
)

calibration["dataset"] = "Calibration"
validation["dataset"] = "Validation"

df = pd.concat(
    [calibration, validation],
    ignore_index=True
)

# Median iris position for each target
summary = df.groupby(
    ["dataset", "target_name"]
)[["iris_x", "iris_y"]].median().reset_index()

targets = [
    "TOP_LEFT", "TOP_CENTER", "TOP_RIGHT",
    "MIDDLE_LEFT", "CENTER", "MIDDLE_RIGHT",
    "BOTTOM_LEFT", "BOTTOM_CENTER", "BOTTOM_RIGHT"
]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for dataset in ["Calibration", "Validation"]:

    data = summary[summary["dataset"] == dataset]

    axes[0].scatter(
        data["iris_x"],
        data["iris_y"],
        label=dataset,
        s=80
    )

    for _, row in data.iterrows():
        axes[0].annotate(
            row["target_name"],
            (row["iris_x"], row["iris_y"]),
            fontsize=7
        )

axes[0].set_title("Iris coordinate distribution")
axes[0].set_xlabel("Iris X")
axes[0].set_ylabel("Iris Y")
axes[0].legend()
axes[0].grid()

for dataset in ["Calibration", "Validation"]:

    data = summary[summary["dataset"] == dataset]

    data = data.set_index("target_name").reindex(targets)

    axes[1].plot(
        range(9),
        data["iris_x"],
        marker="o",
        label=f"{dataset} X"
    )

    axes[1].plot(
        range(9),
        data["iris_y"],
        marker="x",
        label=f"{dataset} Y"
    )

axes[1].set_xticks(range(9))
axes[1].set_xticklabels(targets, rotation=60)
axes[1].set_title("Iris measurements across targets")
axes[1].legend()
axes[1].grid()

plt.tight_layout()
plt.show()
