# %% [markdown]
# # 第 1 课　心室腔找准了，心肌呢？
#
# 课前问题：同一帧上，你预计心室腔和心肌哪一个偏差更大？你准备从哪段边界判断？
#
# 从课页下载 cases.npz。在本机，把数据和笔记本放在同一目录。在 Colab 打开笔记本，出现文件选择框时选齐这些数据文件。
#
# 课前阅读：[EchoXFlow · Dense annotations](https://huggingface.co/datasets/Ahus-AIM/EchoXFlow#data-types-see-table-3-of-the-paper-for-details) 和 [CAMUS 数据说明](https://www.creatis.insa-lyon.fr/Challenge/camus/databases.html)。写下两种参考描线的来源。

# %% [markdown]
# 先把课前的判断写在下格。第一个画面只显示自动心肌轮廓。

# %%
我的判断 = ""  # 写下你准备先查哪一段边界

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

# %%
example = int(np.flatnonzero(cases["exam"] == "exam_2721f1a8ff5e5c90")[0])
fig, ax = plt.subplots(figsize=(4, 4))
overlay(ax, cases["image"][example], cases["label"][example] == 2)
plt.show()

# %% [markdown]
# 沿同一段壁分别看内缘和外缘。运行下一格揭开参考，青色实线是模型，橙色虚线是参考。再和 CAMUS 的人工描线比较。

# %%
camus = np.flatnonzero(cases["split"] == "camus-test")[0]
fig, axs = plt.subplots(2, 2, figsize=(7, 7))
for row, i in enumerate([example, camus]):
    for col, (name, label) in enumerate([("cavity", 1), ("wall", 2)]):
        pred = cases["label"][i] == label
        ref = cases[name][i]
        overlay(axs[row, col], cases["image"][i], pred, ref)
        axs[row, col].set_title(f"{cases['exam'][i][-8:]} · {name} · {dice(pred, ref):.3f}")
plt.tight_layout()
plt.show()

# %% [markdown]
# 先核对第 38 帧的像素计数。TP 是重合部分，FP 是多画的部分，FN 是漏掉的部分。下方的 IoU 使用并集作为分母。

# %%
def count_pixels(row):
    print(cases["exam"][row], "frame", cases["frame"][row])
    for name, label in [("cavity", 1), ("wall", 2)]:
        prediction = cases["label"][row] == label
        reference = cases[name][row]
        tp = (prediction & reference).sum()
        fp = (prediction & ~reference).sum()
        fn = (~prediction & reference).sum()
        iou = tp / (tp + fp + fn)
        print(f"{name}   TP {tp}   FP {fp}   FN {fn}   Dice {dice(prediction, reference):.3f}   IoU {iou:.3f}")

count_pixels(example)

# %% [markdown]
# 选另一例 EchoXFlow 检查。最左侧是数组行号，末尾是视频帧号。下一个单元格默认选第一条，你也可以把 second_example 改成下面列出的另一个行号。

# %%
choices = [i for i in np.flatnonzero(cases["split"] == "replication") if i != example]
for i in choices:
    print(i, cases["exam"][i], "frame", cases["frame"][i])

# %%
second_example = choices[0]
if second_example not in choices:
    raise ValueError("请使用上一个单元格列出的行号。")
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
for ax, (name, label) in zip(axes, [("cavity", 1), ("wall", 2)]):
    prediction = cases["label"][second_example] == label
    overlay(ax, cases["image"][second_example], prediction, cases[name][second_example])
    ax.set_title(name)
fig.suptitle(f"EchoXFlow · {cases['exam'][second_example][-4:]} · frame {cases['frame'][second_example]} · device reference")
plt.tight_layout()
plt.show()
count_pixels(second_example)

# %% [markdown]
# 把这两张图放在一起。找出一处多画和一处漏画。哪一处从内缘就开始偏了？
