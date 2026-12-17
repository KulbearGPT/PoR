# %% [markdown]
# # 第 2 课　几何假设与可行性验证
#
# **如果已经知道内缘，能不能直接向外画出心肌？**
#
# 沿第 38 帧的设备内缘重画两次心肌，比较 3 毫米和首帧平均宽度。保留第 3 帧的测量图和两张第 38 帧的图，用白箭头说明起点与长度各从哪里来。
#
# 从课页下载 `cases.npz` 和 `open-arc.npz`。本机运行时与笔记本放在同一目录。在 Colab 出现文件选择框时选齐两个数据文件。
#
# [SciPy 的距离变换示例](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html#examples)中，`sampling=[2,1]` 表示行距 2 毫米、列距 1 毫米。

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
# ## 从一张封闭的腔室掩膜开始
#
# 左图用负数表示腔内，正数表示腔外。右图沿整个血池外扩，青线在瓣口之间连成一条横带。`width_mm` 默认为 8，换成 4 或 12 毫米，瓣口和侧壁会一起变窄或变宽。网页白圈右移一格时读数由 1.336 增至 2.004 毫米，后一格落在 2 毫米带外。

# %%
c = cases["cavity"][i]
spacing = cases["spacing"][i]  # 行、列，单位 mm
d = edt(~c, sampling=spacing) - edt(c, sampling=spacing)
# 网页白圈的起点和右边一格。行列从 0 开始。
for col in (176, 177):
    distance = d[143, col]
    print(f"行 143，列 {col}，距离 {distance:.3f} mm，落在 2 mm 带内　{0 < distance <= 2}")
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
# ## 在第 3 帧测量，沿第 38 帧的开弧重画
#
# 第 3 帧的 46 对点提供平均宽度。第 38 帧的内缘提供起点和方向。先保留 `w = mean_width` 的图，改成 `w = 3` 后重跑下格。白箭头从同一处出发，终点随长度移动。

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
    ref = cases["wall"][i]
    print(f"{width:.3f} mm   Dice {dice(mask, ref):.3f}   多画 {(mask & ~ref).sum()} 格   漏画 {(~mask & ref).sum()} 格")

# %% [markdown]
# 第 38 帧上，3 毫米带漏画 4,030 格，Dice 为 0.468。首帧均宽 8.813 毫米时只漏画 340 格，Dice 达到 0.969。两次都用了这帧的设备内缘。若只给灰度图，还要先找出白箭头的起点。
