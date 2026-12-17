# %% [markdown]
# # 第 1 课　基线模型与误差分析
#
# **为什么心室腔找准了，心肌却画不准？**
#
# 先用 EchoXFlow 第 38 帧复现课堂图和像素计数。再换一次检查，保留腔室和心肌的并排图，说明一段室壁的偏差从哪里开始。
#
# 从课页下载 `cases.npz`。本机运行时把文件和笔记本放在同一目录。使用 Colab 时，从第一格往下运行，出现文件选择框时选择这个文件。

# %%
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def load_course_file(name):
    paths = [folder / (name + ".npz") for folder in (Path("."), Path("data"), Path("../data"))]
    path = next((p for p in paths if p.exists()), None)
    if path is None:
        try:
            from google.colab import files
        except ImportError:
            raise FileNotFoundError(f"请把 {name}.npz 放在当前目录或 ../data") from None
        print(f"请选择 {name}.npz")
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
example = int(np.flatnonzero((cases["exam"] == "exam_2721f1a8ff5e5c90") & (cases["frame"] == 38))[0])
print("数组行号", example, "检查", cases["exam"][example], "视频帧号", cases["frame"][example])

# %% [markdown]
# ## 同一帧的腔室和心肌
#
# 每行是一帧，左列看腔室，右列看心肌。青实线是模型预测，橙虚线是参考。第一行是 EchoXFlow 的设备追踪，第二行是 CAMUS 的人工描线。第一行的两条白色短线标出第 80 行、第 150 至 175 列。

# %%
camus = np.flatnonzero(cases["split"] == "camus-test")[0]
fig, axs = plt.subplots(2, 2, figsize=(7, 7))
for row, i in enumerate([example, camus]):
    for col, (name, label) in enumerate([("cavity", 1), ("wall", 2)]):
        pred = cases["label"][i] == label
        ref = cases[name][i]
        overlay(axs[row, col], cases["image"][i], pred, ref)
        if i == example:
            axs[row, col].plot([149.5,175.5],[80,80], color="white", linewidth=1.5)
        axs[row, col].set_title(f"{cases['exam'][i][-8:]} · {name} · {dice(pred, ref):.3f}")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 从第 80 行读到整幅图
#
# 先沿着白线从血池向外看。模型和设备都选中的像素算重合（TP），只有模型选中的算多画（FP），只有设备选中的算漏画（FN）。接着对整幅图做相同的计数。Dice 的分子和分母各加 1 作平滑，IoU 用并集作分母。

# %%
# 行列从 0 开始。切片的右端取 176，最后一格是第 175 列。
columns = np.arange(150, 176)
model = cases["label"][example, 80, 150:176] == 2
device = cases["wall"][example, 80, 150:176]
for name, selected in [("多画", model & ~device), ("重合", model & device), ("漏画", ~model & device)]:
    print(name, int(selected.sum()), "格，列号", columns[selected])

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
# ## 换一次检查
#
# 下方列出可选的两次检查。默认用第一条的数组行号 30，对应 be94 的第 125 帧。想看另一例时，把下一格的 `second_example` 改成 31，再运行该格。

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
# 保留最后一组叠图。图注写明检查号、帧号和参考来源，描述同一段室壁的内缘和外缘分别偏向哪里。下次汇报时，用这张图讲一个发现和你尝试过的办法。
