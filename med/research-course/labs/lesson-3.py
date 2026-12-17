# %% [markdown]
# # 第 3 课　参数标定与基线改进
#
# **如果内缘也由模型预测，我们还能这样做吗？**
#
# 比较 5c90 与 be94 的三幅预测。每次用三参数结果分别减原模型和只调宽度的分数，结合一段具体室壁来解释差值。
#
# 从课页下载 `cases.npz`。本机运行时与笔记本放在同一目录。在 Colab 出现文件选择框时选这个文件。
#
# [nnU-Net 项目介绍](https://github.com/MIC-DKFZ/nnUNet#nnunet)说明了模型怎样配置分割流程。练习从已经保存的标签图开始，腔室提供距离，心房和心肌提供收笔线索。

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
def distances(label, spacing):
    cavity, wall, atrium = label == 1, label == 2, label == 3
    if not cavity.any() or not wall.any():
        return np.full(label.shape, 200., dtype="f"), np.zeros(label.shape, dtype="f")
    d = edt(~cavity, sampling=spacing) - edt(cavity, sampling=spacing)
    g = edt(~atrium, sampling=spacing) - edt(~wall, sampling=spacing) if atrium.any() else np.full_like(d, 100.)
    return d.astype("f"), g.astype("f")

from scipy.special import expit

def render(d, g, offset, width, bias):
    return (expit(offset + width - d) - expit(offset - d)) * expit(g + bias)

# %% [markdown]
# ## 从六次检查拟合三个数
#
# 每次检查贡献五帧。从自动标签得到的距离 d 和瓣口提示 g 保持不变。让偏移、宽度和开口偏置一起变化，寻找平均软 Dice 损失较小的组合。

# %%
from scipy.optimize import minimize
import torch
torch.set_num_threads(2)

def fit_protocol(items):
    # 裁去远离内膜的像素以加速拟合。分母中的参考面积取自整帧。
    samples = []
    for d, g, y in items:
        near = (d > -18) & (d < 45)
        samples.append((torch.from_numpy(d[near]), torch.from_numpy(g[near]),
                        torch.from_numpy(y[near].astype("f")), int(y.sum())))
    def loss_and_gradient(values):
        params = torch.tensor(values, dtype=torch.float32, requires_grad=True)
        offset, width, bias = params.unbind()
        losses = []
        for d, g, y, area in samples:
            prob = ((offset + width - d).sigmoid() - (offset - d).sigmoid()) * (g + bias).sigmoid()
            losses.append(1 - (2 * (prob * y).sum() + 1) / (prob.sum() + area + 1))
        loss = torch.stack(losses).mean()
        loss.backward()
        return loss.item(), params.grad.numpy().astype(float)
    fit = minimize(loss_and_gradient, [0., 10., 0.], jac=True, method="L-BFGS-B",
                   bounds=[(-8, 8), (1, 25), (-12, 12)], options={"ftol": 1e-10, "maxiter": 80})
    return fit.x

train = np.flatnonzero(cases["split"] == "pilot")
held = np.flatnonzero(cases["split"] == "replication")
train_ids, counts = np.unique(cases["exam"][train], return_counts=True)
assert len(train_ids) == 6 and np.all(counts == 5)
assert set(train_ids).isdisjoint(cases["exam"][held])
fields = [distances(label, mm) for label, mm in zip(cases["label"], cases["spacing"])]
params = fit_protocol([(*fields[i], cases["wall"][i]) for i in train])
print("偏移 mm、带宽 mm、开口偏置", params.round(3))

# %% [markdown]
# ## 在另外三次检查上比较三种画法
#
# 只调宽度的画法用同一批三十帧选出平均 Dice 最高的宽度。三种预测从左到右依次是原模型、只调宽度、三个参数。最后两列都是用三参数得分减去同一行的另一个分数。

# %%
widths = np.arange(2, 15, 2)
def width_mask(i, width):
    d, g = fields[i]
    return (d > 0) & (d <= width) & (g >= 0)
scores = [np.mean([dice(width_mask(i, w), cases["wall"][i]) for i in train]) for w in widths]
for width, score in zip(widths, scores):
    print(f"{width:2} mm   训练帧平均 Dice {score:.4f}")
chosen = widths[np.argmax(scores)]
print("训练检查选出的宽度", chosen, "mm")
print("拟合用的检查", sorted({str(e)[-4:] for e in cases["exam"][train]}))
print("留出检查　原模型　只调宽度　三参数　三参数减原模型　三参数减只调宽度")
for i in held:
    raw = cases["label"][i] == 2
    continuous = render(*fields[i], *params) > .5
    base, width_only, fitted = [dice(y, cases["wall"][i]) for y in (raw, width_mask(i, chosen), continuous)]
    print(f"{str(cases['exam'][i])[-4:]}　{base:.4f}　{width_only:.4f}　{fitted:.4f}　{fitted-base:+.4f}　{fitted-width_only:+.4f}")
for i in held:
    fig, axs = plt.subplots(1, 3, figsize=(9, 3.4))
    fig.suptitle(f"{str(cases['exam'][i])[-4:]} · frame {cases['frame'][i]}")
    predictions = [cases["label"][i] == 2, width_mask(i, chosen), render(*fields[i], *params) > .5]
    if str(cases["exam"][i]).endswith("5c90"):
        for name, mask in zip(["原模型", "只调宽度", "三个参数", "设备参考"], predictions + [cases["wall"][i]]):
            columns = np.flatnonzero(mask[80, 128:]) + 128
            print(f"{name}　第 80 行右侧心肌所在列", columns)
    for ax, mask, name in zip(axs, predictions, ["Frozen", "Width fit", "Three parameters"]):
        overlay(ax, cases["image"][i], mask, cases["wall"][i])
        ax.set_title(name)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# 5c90 的三参数结果比只调宽度高约 0.0457，比原模型低约 0.0231。第 80 行右侧，它把宽度组的心肌带从 150–166 列移到了 152–168 列，仍然比设备早 7 格结束。be94 的排序变了，三参数比只调宽度低约 0.0391，比原模型高约 0.0429。
