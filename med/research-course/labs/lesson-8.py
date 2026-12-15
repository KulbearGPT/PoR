# %% [markdown]
# # 第 8 课　换到三腔心，哪条轮廓画得更好？
#
# [课前阅读](https://metrics-reloaded.dkfz.de/metric-demo/segmentation)。打开 Metrics Reloaded 的 Segmentation Metrics Playground。从重合状态移动预测，再在一侧添一小段。分别记下 Dice 和 HD95 怎么变。网页练习随后换成真实三腔心轮廓。
#
# 两条预测中，一条多盖住了一点心肌，另一条少了一截偏远的假轮廓。若你关心局部边界偏离，先看哪个指标？
#
# 从课页下载 view-comparison.npz。在本机，把数据和笔记本放在同一目录。在 Colab 打开笔记本，出现文件选择框时选齐这些数据文件。

# %% [markdown]
# 先写下你更在意哪种轮廓误差。读图时先看青线与橙线，等你判断后再运行算分单元格。

# %%
我先看 = ""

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
data = load_course_file("view-comparison")

# %%
view = "A3C"   # 也可试 A4C 或 A2C
v = list(data["views"]).index(view)
methods = list(data["methods"])
# 两种画法并排放在同一帧上。可将方法改为 methods 里的其他名称。
compare = ("continuous", "joint")
fig, axs = plt.subplots(1, 2, figsize=(7, 3.6))
for ax, method in zip(axs, compare):
    pred = data["prediction"][v, methods.index(method)]
    ref = data["wall"][v]
    overlay(ax, data["image"][v], pred, ref)
    ax.set_title(method)
    print(method, "重合 / 多画 / 漏画", (pred & ref).sum(), (pred & ~ref).sum(), (~pred & ref).sum())
    if view == "A3C":
        from scipy.ndimage import binary_erosion
        boundary = pred ^ binary_erosion(pred)
        distances = edt(~boundary, sampling=data["spacing"][v])
        print("设备边界点 (行 240, 列 99) 到预测边界", round(distances[240,99], 2), "mm")
plt.tight_layout()
plt.show()
print(data["exam"][v], "frame", data["frame"][v], "spacing (row, col) mm",data["spacing"][v])

# %%
from scipy.ndimage import binary_erosion
def metrics(pred, ref, spacing):
    score = dice(pred,ref)
    if not pred.any() or not ref.any():
        penalty = np.linalg.norm((np.array(pred.shape)-1)*spacing) if pred.any() or ref.any() else 0.
        return np.array([score,penalty,penalty])
    a = pred ^ binary_erosion(pred)
    b = ref ^ binary_erosion(ref)
    ab = edt(~b, sampling=spacing)[a]
    ba = edt(~a, sampling=spacing)[b]
    hd95 = max(np.quantile(ab,.95),np.quantile(ba,.95))
    assd = (ab.mean()+ba.mean())/2
    return np.array([score,hd95,assd])

# %%
for j,name in enumerate(methods):
    m=metrics(data["prediction"][v,j],data["wall"][v],data["spacing"][v])
    print(name, " Dice / HD95 mm / ASSD mm", np.round(m,3))
    np.testing.assert_allclose(m,data["frame_scores"][v,j],atol=1e-6)
# 先读所选切面的逐检查结果，再看三个切面的汇总。
selected = data["cohort_view"] == view
pairs = data["cohort"][selected]
first, second = [methods.index(m) for m in compare]
print(view, len(pairs), "次检查。每项按", compare[0], "、", compare[1], "、后者减前者 排列")
print("序号　Dice　　　　　　　　　HD95 (mm)　　　　　　　 ASSD (mm)")
for j, pair in enumerate(pairs, 1):
    values = []
    for a, b in zip(pair[first], pair[second]):
        values.append(f"{a:.4f} {b:.4f} {b-a:+.4f}" if np.isfinite([a,b]).all() else "无记录")
    print(f"{j:2d}　" + "　".join(values))
gaps = pairs[:, second] - pairs[:, first]
if np.isfinite(gaps[:, :2]).all():
    print("Dice 和 HD95 差都小于零的检查数", ((gaps[:, 0] < 0) & (gaps[:, 1] < 0)).sum())
print("各切面汇总，按减法顺序列出两个均值、平均差和配对区间")

for vname in data["views"]:
    group=data["cohort"][data["cohort_view"]==vname]
    idx1,idx2=methods.index(compare[1]),methods.index(compare[0])
    rng=np.random.default_rng(20261206)
    indices=rng.integers(len(group),size=(10000,len(group)))
    diff=group[:,idx1]-group[:,idx2]
    print(vname,len(group),"次检查，",compare[1],"减",compare[0])
    for k,name in enumerate(data["metrics"]):
        if not np.isfinite(diff[:,k]).all():
            print(name, "所选方法缺少该指标的队列记录")
            continue
        lo,hi=np.quantile(diff[indices,k].mean(1),[.025,.975])
        print(f"{name}: {group[:,idx1,k].mean():.3f} / {group[:,idx2,k].mean():.3f}, 差 {diff[:,k].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")

# %% [markdown]
# 在 A3C 表里选一行，算一次 Dice 差和 HD95 差。对照 31 次检查的平均差和区间，解释为什么同为负数，两个指标的含义却不同。
