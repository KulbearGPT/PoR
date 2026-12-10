# %% [markdown]
# # 第 2 课　知道内膜，能画出设备的心肌带吗？
#
# 课前问题：一排相邻像素中心相距 0.5 mm；从最后一个腔内中心向外数，第 1、3、5 个中心有哪几个落在 2 mm 带内？
#
# 材料：cases.npz、open-arc.npz。本地解压后从 labs 目录运行；在 Colab 打开本笔记，出现文件选择框时上传材料。
#
# 课前阅读：[SciPy 的距离变换示例](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html#examples)。在 sampling=[2,1] 的例子中，各沿行、列移动一格，距离各是多少？

# %% [markdown]
# 先在下格写出三个像素中心到腔内的距离。

# %%
我的距离 = []  # 第 1、3、5 格，单位 mm

# %%
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt as edt

def load_course_file(name):
    paths = [folder / (name + ".npz") for folder in (Path("."), Path("data"), Path("../data"))]
    path = next((p for p in paths if p.exists()), None)
    if path is None:
        try:
            from google.colab import files
        except ImportError:
            raise FileNotFoundError(f"请把 {name}.npz 放在当前目录或 ../data") from None
        print(f"请选择 {name}.npz，也可以一次选齐本课用到的文件")
        files.upload()
        path = next((p for p in paths if p.exists()), None)
        if path is None:
            raise FileNotFoundError(name + ".npz")
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)

def dice(a, b):
    return (2 * (a & b).sum() + 1) / (a.sum() + b.sum() + 1)

def overlay(ax, image, prediction=None, reference=None):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    for mask, color, style in ((reference, "#ffba70", "--"), (prediction, "#43decc", "-")):
        if mask is not None and mask.any() and not mask.all():
            ax.contour(mask, levels=[0.5], colors=[color], linewidths=1.2, linestyles=[style])
    ax.set_axis_off()

cases = load_course_file("cases")

arc = load_course_file("open-arc")
i = int(arc["index"])

# %% [markdown]
# 把 width_mm 改为 4、8、12，观察瓣口是否也长出了一条带。腔内取负，腔外取正，每一格存的是到另一类最近像素中心的距离。

# %%
c = cases["cavity"][i]
spacing = cases["spacing"][i]  # 行、列，单位 mm
d = edt(~c, sampling=spacing) - edt(c, sampling=spacing)
width_mm, offset_mm = 8., 0.
band = (offset_mm < d) & (d <= offset_mm + width_mm)
fig, axs = plt.subplots(1, 2, figsize=(7, 3.5))
field = axs[0].imshow(d, cmap="RdBu_r", vmin=-16, vmax=16)
axs[0].contour(c, levels=[.5], colors="black", linewidths=.7)
axs[0].axis("off")
fig.colorbar(field, ax=axs[0], label="mm", shrink=.7)
overlay(axs[1], cases["image"][i], band, cases["wall"][i])
plt.tight_layout()
plt.show()

# %% [markdown]
# 测首个跟踪时刻每对对应顶点间的直线距离。把平均值沿后来一帧的真实开弧向外量；运行时试着把 w 改成 3 mm。

# %%
lengths = np.linalg.norm(arc["outer0_mm"] - arc["inner0_mm"], axis=1)
mean_width = lengths.mean()
w = mean_width
outer = arc["inner_xy"] + w * arc["normal_per_mm_xy"]
fig, axs = plt.subplots(1, 2, figsize=(7, 3.5))
for ax, im, inner, out in [(axs[0], arc["image0"], arc["inner0_xy"], arc["outer0_xy"]),
                            (axs[1], cases["image"][i], arc["inner_xy"], outer)]:
    overlay(ax, im)
    ax.plot(*inner.T, color="#ffba70")
    ax.plot(*out.T, color="#43decc")
# A、B、C 是三对示例顶点，平均宽度使用整条弧的所有配对点。
for letter, vertex in zip("ABC", [10, 21, 35]):
    start, end = arc["inner0_xy"][vertex], arc["outer0_xy"][vertex]
    axs[0].plot(*np.stack([start, end]).T, color="white", marker="o", ms=2, lw=1.3)
    axs[0].annotate(letter, end, xytext=(3, 3), textcoords="offset points",
                    color="white", bbox=dict(facecolor="#182523", pad=1, edgecolor="none"))
    print(f"{letter}   {lengths[vertex]:.2f} mm")
vertex = 35
axs[1].annotate("", xy=outer[vertex], xytext=arc["inner_xy"][vertex],
                arrowprops=dict(arrowstyle="-|>", color="white", shrinkA=0, shrinkB=0, lw=1.6))
axs[0].set_title(f"First tracked frame · {int(arc['frame0'])}")
axs[1].set_title(f"Later frame · {cases['frame'][i]} · {w:.2f} mm")
plt.tight_layout()
plt.show()
for width, mask in zip(arc["widths"], arc["bands"]):
    print(f"{width:.3f} mm   Dice {dice(mask, cases['wall'][i]):.3f}")

# %% [markdown]
# 上述五个掩膜用设备数据工具的原始栅格化方法生成。交一张首帧测量和后帧外推的对照，指出这一步在新检查上需要谁提供什么。
