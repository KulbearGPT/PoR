# %% [markdown]
# # 第 1 课　心室腔找准了，心肌呢？
#
# 课前问题：同一帧上，你预计心室腔和心肌哪一个偏差更大？你准备从哪段边界判断？
#
# 材料：cases.npz。本地解压后从 labs 目录运行；在 Colab 打开本笔记，出现文件选择框时上传材料。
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
# 换另一张图验证自己的判断。把代码里的 example 换成下面任意一个行号。交两句图注，指出哪段边界吻合，哪段偏离，以及参考由谁画出。

# %%
for i in np.flatnonzero(cases["split"] == "replication"):
    print(i, cases["exam"][i], "frame", cases["frame"][i])
