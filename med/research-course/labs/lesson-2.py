# %% [markdown]
# # 第 2 课　知道内膜，能画出设备的心肌带吗？
#
# 课前问题：一排相邻像素中心相距 0.5 mm；从最后一个腔内中心向外数，第 1、3、5 个中心有哪几个落在 2 mm 带内？
#
# 从课页下载 cases.npz、open-arc.npz。在本机，把数据和笔记本放在同一目录。在 Colab 打开笔记本，出现文件选择框时选齐这些数据文件。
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
# 网页白圈的起点和右边一格。行列从 0 开始。
for col in (176, 177):
    distance = d[143, col]
    print(f"行 143，列 {col}，距离 {distance:.3f} mm，落在 2 mm 带内：{0 < distance <= 2}")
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
print(f"第 {int(arc['frame0'])} 帧，{len(lengths)} 对点，平均宽度 {mean_width:.3f} mm")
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
print("下面五行使用预先保存的掩膜。w 只改变右图的外缘。")
for width, mask in zip(arc["widths"], arc["bands"]):
    print(f"{width:.3f} mm   Dice {dice(mask, cases['wall'][i]):.3f}")

# %% [markdown]
# 把 w 从 mean_width 改成 3，重画右图。白箭头的哪一端没动？如果只有灰度视频，程序怎么找到这一端？
