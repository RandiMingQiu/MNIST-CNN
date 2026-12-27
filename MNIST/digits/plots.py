"""使用无窗口画布，服务器和本地都能生成同样的学习报告。"""

from matplotlib.figure import Figure


def plot_history(history, path):
    # 直接创建 Figure，避免依赖 GUI 事件循环。调用方传入按轮次排列、至少含一轮的训练记录。
    fig = Figure(figsize=(7, 4), layout="constrained")
    ax = fig.subplots()
    epochs = [row["epoch"] for row in history]
    for key, label, color in [
        ("train_loss", "Training", "#2057ad"),
        ("val_loss", "Validation", "#cb4b26"),
    ]:
        # 同一次实验的字段一致。微调没有 val_loss，缺少时只绘制训练曲线，不用零值替代。
        if key in history[0]:
            ax.plot(epochs, [r[key] for r in history], "o-", label=label, color=color)
    ax.set(xlabel="Epoch", ylabel="Cross-entropy", title="Learning curve")
    # 轮数较多时减少横坐标标签密度。步长至少为 1，单轮训练也能正常绘制。
    ax.set_xticks(epochs[:: max(1, len(epochs) // 12)])
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    fig.savefig(path, dpi=150)


def plot_evaluation(result, name, path, custom=False):
    # 把评估集来源写在标题里，避免把自采图片回放成绩误认为官方测试集成绩。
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
    # 评估器返回 CPU 整数矩阵。颜色深浅表示绝对样本数，比较各类召回率时还需分别除以每行总和。
    matrix = result.matrix.numpy()
    ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    for i in range(10):
        for j in range(10):
            count = matrix[i, j]
            # 空白格代表零次。深色背景使用白字，坐标按 (列, 行) 绘制，保持与 matrix[i, j] 的方向一致。
            if count:
                color = "white" if count > matrix.max() * 0.55 else "#172f4a"
                ax.text(j, i, str(count), ha="center", va="center", fontsize=9, color=color)
    ax.set(xticks=range(10), yticks=range(10), xlabel="Prediction", ylabel="True digit")
    ax.set_title("Confusion matrix", pad=12)
    right.suptitle("Mistakes   /   true → predicted" if result.errors else "No mistakes")
    axes = right.subplots(3, 4)
    # 先关闭全部坐标轴，剩余空位保持空白。错例为零或少于 12 张也能生成同尺寸的报告。
    for ax in axes.flat:
        ax.axis("off")
    # 按数据顺序取前面的错例，而非按置信度挑选。固定 0～255 灰度范围以保留图片间的亮度差异。
    for ax, (image, actual, pred) in zip(axes.flat, result.errors, strict=False):
        ax.imshow(image.numpy(), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{actual} → {pred}", color="#ac3c19", fontsize=11)
    fig.savefig(path, dpi=150)
