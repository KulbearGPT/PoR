# %% [markdown]
# # 第 7 课　标三次检查，能省下一半标注吗？
#
# [课前阅读](https://scikit-learn.org/stable/modules/cross_validation.html#group-k-fold)。读 scikit-learn 的 Group K-fold 三受试者例子。找出编号 1 的样本在哪一次划分里一起进入测试。把 subject 换成检查，把 sample 换成视频帧。
#
# 只能标三十帧，你会从一次检查取三十帧，还是从六次检查各取五帧？你想让模型学会哪种变化？
#
# 从课页下载 cases.npz、paired-results.npz。在本机，把数据和笔记本放在同一目录。在 Colab 打开笔记本，出现文件选择框时选齐这些数据文件。

# %% [markdown]
# 写下同样三十帧要分给几次检查，以及你的理由。

# %%
我选择的检查数 = 0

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

# %%
from scipy.optimize import minimize
import torch
torch.set_num_threads(2)

def fit_protocol(items):
    # 裁去远离内膜的像素以加速拟合；分母中的参考面积取自整帧。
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

# %%
archive = load_course_file("paired-results")

def interval(paired):
    # 每次抽取相同的一批留出检查给两个方法，保留配对。
    per_exam = np.mean(paired, axis=0)
    rng = np.random.default_rng(20261206)
    draws = rng.integers(len(per_exam), size=(10000, len(per_exam)))
    return np.quantile(per_exam[draws].mean(axis=1), [.025, .975])

def paper_comparison(left, right, budget, other_budget=None):
    a = list(archive["budgets"]).index(budget)
    b = list(archive["budgets"]).index(other_budget or budget)
    differences = archive[left][a] - archive[right][b]
    lo, hi = interval(differences)
    print("六组各自的配对差", np.round(differences.mean(axis=1), 4))
    print(f"平均 {differences.mean():+.4f}，检查配对 95% 区间 [{lo:+.4f}, {hi:+.4f}]")
    return differences

# %% [markdown]
# 按论文设计逐一取训练子集，把六次检查档的同一套标定只拟合一次。最后一列是课堂三次独立检查各一帧的结果。

# %%
train = np.flatnonzero(cases["split"]=="pilot")
held = np.flatnonzero(cases["split"]=="replication")
fields = [distances(label,mm) for label,mm in zip(cases["label"],cases["spacing"])]
print("课堂留出检查顺序", [str(e)[-4:] for e in cases["exam"][held]])
subsets = {}
for b, budget in enumerate(archive["budgets"]):
    for group in range(6):
        members = tuple(archive["pilot_exams"][archive["selection"][b,group]])
        if members not in subsets:
            selected = train[np.isin(cases["exam"][train],members)]
            assert len(selected) == 5*len(members)
            assert set(members).isdisjoint(cases["exam"][held])
            values=fit_protocol([(*fields[i],cases["wall"][i]) for i in selected])
            test_dice=[dice(render(*fields[i],*values)>.5,cases["wall"][i]) for i in held]
            subsets[members]=(values,np.mean(test_dice))
            print(f"{budget} 次训练检查", [e[-4:] for e in members], values.round(2), "课堂三帧", np.round(test_dice,3), "平均", round(np.mean(test_dice),3))
        # 上一课的 24 例结果已缓存。这里核查自己在训练检查上得到的参数。
        saved = archive["parameters"][b,group]
        if not np.allclose(subsets[members][0],saved,atol=.05):
            print("与论文参数不同：",members,saved.round(3))
assert len(subsets)==13
for budget in (1, 3, 6):
    scores = [score for members, (_, score) in subsets.items() if len(members) == budget]
    print(f"{budget} 例训练，{len(scores)} 种组合，课堂三帧平均 Dice 范围 {min(scores):.4f} 至 {max(scores):.4f}")

# %% [markdown]
# 画论文的预算曲线。每条线各点均按相同的 24 次评估检查计算，阴影是按检查重抽样的区间。

# %%
fig, ax = plt.subplots(figsize=(6,3.5))
for name,legend in [("continuous","3-parameter fit"),("width","Width fit"),("unet2d","2D U-Net"),
                    ("unet3d","3D U-Net"),("joint","Learned model")]:
    values=archive[name]
    avg=values.mean(axis=(1,2))
    bounds=np.array([interval(per_budget) for per_budget in values])
    ax.plot([1,3,6],avg,marker="o",label=legend)
    ax.fill_between([1,3,6],bounds[:,0],bounds[:,1],alpha=.08)
ax.set(xticks=[1,3,6],xlabel="Annotated examinations",ylabel="A4C myocardial Dice")
ax.legend(fontsize=8,ncol=2)
plt.tight_layout()
plt.show()

# %%
for b in [1,3,6]:
    print("完整模型 减 三参数标定；训练检查", b)
    paper_comparison("joint","continuous",b)
print("完整实验，24 次留出检查的平均 Dice")
for name, k in [("joint", 3), ("joint", 6), ("continuous", 6), ("budget_direct", 6), ("no_virtual", 6)]:
    pos = list(archive["budgets"]).index(k)
    print(f"{k} 例 {name}　{archive[name][pos].mean():.5f}")
print("三例完整模型 减 六例早期直接输出")
paper_comparison("joint","budget_direct",3,6)
print("三例完整模型 减 六例同架构无合成")
paper_comparison("joint","no_virtual",3,6)

# %% [markdown]
# 从十三次拟合里挑两个单例，比较三帧平均分。换到完整实验，固定三例完整模型，说清两次换了谁和它比较。
