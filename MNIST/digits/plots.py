"""使用无窗口画布，服务器和本地都能生成同样的学习报告。"""

from matplotlib.figure import Figure


def plot_history(history, path):
    fig = Figure(figsize=(7, 4), layout="constrained")
    ax = fig.subplots()
    epochs = [row["epoch"] for row in history]
    for key, label, color in [
        ("train_loss", "Training", "#2057ad"),
        ("val_loss", "Validation", "#cb4b26"),
    ]:
        if key in history[0]:
            ax.plot(epochs, [r[key] for r in history], "o-", label=label, color=color)
    ax.set(xlabel="Epoch", ylabel="Cross-entropy", title="Learning curve")
    ax.set_xticks(epochs[:: max(1, len(epochs) // 12)])
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    fig.savefig(path, dpi=150)


def plot_evaluation(result, name, path, custom=False):
    dataset = "Custom" if custom else "MNIST"
    fig = Figure(figsize=(11, 6), layout="constrained", facecolor="#f6f8fc")
    left, right = fig.subfigures(1, 2, width_ratios=[1.15, 1])
    fig.suptitle(
        f"{dataset}   /   {name.upper()}     •     {result.accuracy:.2%} accuracy"
        f"     •     {result.matrix.sum().item():,} examples",
        fontsize=16,
        fontweight="bold",
        color="#172f4a",
    )
    ax = left.subplots()
    matrix = result.matrix.numpy()
    ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    for i in range(10):
        for j in range(10):
            count = matrix[i, j]
            if count:
                color = "white" if count > matrix.max() * 0.55 else "#172f4a"
                ax.text(j, i, str(count), ha="center", va="center", fontsize=9, color=color)
    ax.set(xticks=range(10), yticks=range(10), xlabel="Prediction", ylabel="True digit")
    ax.set_title("Confusion matrix", pad=12)
    right.suptitle("Mistakes   /   true → predicted" if result.errors else "No mistakes")
    axes = right.subplots(3, 4)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (image, actual, pred) in zip(axes.flat, result.errors, strict=False):
        ax.imshow(image.numpy(), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{actual} → {pred}", color="#ac3c19", fontsize=11)
    fig.savefig(path, dpi=150)
