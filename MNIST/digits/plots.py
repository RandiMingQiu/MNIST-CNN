"""用 Matplotlib 生成损失曲线和评估图，无需图形桌面。"""

from matplotlib.figure import Figure


def plot_history(history, path):
    # 直接用 Figure，不启动交互窗口。history 每轮有一条记录。
    fig = Figure(figsize=(7, 4), layout="constrained")
    ax = fig.subplots()
    epochs = [row["epoch"] for row in history]
    for key, label, color in [
        ("train_loss", "Training", "#2057ad"),
        ("val_loss", "Validation", "#cb4b26"),
    ]:
        # 微调没有验证集，图上只画训练损失。
        if key in history[0]:
            ax.plot(epochs, [r[key] for r in history], "o-", label=label, color=color)
    ax.set(xlabel="Epoch", ylabel="Cross-entropy", title="Learning curve")
    # 轮数多时隔几个刻度标一次。只有一轮时，切片步长也不能为 0。
    ax.set_xticks(epochs[:: max(1, len(epochs) // 12)])
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    fig.savefig(path, dpi=150)


def plot_evaluation(result, name, path, custom=False):
    # 自采数据和 MNIST 测试集的图长得一样，用标题区分。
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
    # 颜色表示张数。每类图片总数不同，比较召回率时要除以各自的行和。
    matrix = result.matrix.numpy()
    ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    for i in range(10):
        for j in range(10):
            count = matrix[i, j]
            # 零值留白。绘图坐标是 (x, y)，对应矩阵的 (列, 行)。
            if count:
                color = "white" if count > matrix.max() * 0.55 else "#172f4a"
                ax.text(j, i, str(count), ha="center", va="center", fontsize=9, color=color)
    ax.set(xticks=range(10), yticks=range(10), xlabel="Prediction", ylabel="True digit")
    ax.set_title("Confusion matrix", pad=12)
    right.suptitle("Mistakes   /   true → predicted" if result.errors else "No mistakes")
    axes = right.subplots(3, 4)
    # 错例不足 12 张时，多余的格子留空。
    for ax in axes.flat:
        ax.axis("off")
    # 按数据顺序画前 12 张错例。统一灰度范围，保留图片之间的明暗差别。
    for ax, (image, actual, pred) in zip(axes.flat, result.errors, strict=False):
        ax.imshow(image.numpy(), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{actual} → {pred}", color="#ac3c19", fontsize=11)
    fig.savefig(path, dpi=150)
