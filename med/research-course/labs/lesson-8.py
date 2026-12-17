# %% [markdown]
# # 第 8 课　跨切面泛化与边界评价
#
# **换一个训练时没有见过的心脏切面，方法还有效吗？**
#
# 从三腔心第 138 帧开始，量一处距离，计算整帧分数，再汇总 31 次检查。保留一张双图，配上区分局部、整帧和整批检查的图注。
#
# 从课页下载 view-comparison.npz。在本机，把数据和笔记本放在同一目录。在 Colab 打开笔记本，出现文件选择框时选齐这些数据文件。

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

# %% [markdown]
# ## 三腔心第 138 帧
#
# 保留默认的 `A3C`。左图为三参数标定，右图为学习模型。白圈标出设备边界点，白线连接最近的预测边界点。行列从 0 开始。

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
        distances, nearest = edt(~boundary, sampling=data["spacing"][v], return_indices=True)
        row, col = nearest[:,240,99]
        ax.plot([99,col],[240,row],"w-",lw=1)
        ax.plot(99,240,"wo",mfc="none",ms=7)
        print("最近边界点", (int(row), int(col)))
        print("设备边界点 (行 240, 列 99) 到预测边界", round(distances[240,99], 2), "mm")
plt.tight_layout()
plt.show()
print(data["exam"][v], "frame", data["frame"][v], "spacing (row, col) mm",data["spacing"][v])

# %% [markdown]
# ## 从掩膜复算整帧分数
#
# `ab` 从预测量到参考，`ba` 从参考量到预测。程序把每种方法的三项结果与存档逐一比对。

# %%
from scipy.ndimage import binary_erosion
def metrics(pred, ref, spacing, show_directions=False):
    score = dice(pred,ref)
    if not pred.any() or not ref.any():
        penalty = np.linalg.norm((np.array(pred.shape)-1)*spacing) if pred.any() or ref.any() else 0.
        return np.array([score,penalty,penalty])
    a = pred ^ binary_erosion(pred)
    b = ref ^ binary_erosion(ref)
    ab = edt(~b, sampling=spacing)[a]
    ba = edt(~a, sampling=spacing)[b]
    if show_directions:
        for label, values in [("预测到参考", ab), ("参考到预测", ba)]:
            print(f"{label}　均值 {values.mean():.3f} mm，第 95 百分位 {np.quantile(values,.95):.3f} mm")
    hd95 = max(np.quantile(ab,.95),np.quantile(ba,.95))
    assd = (ab.mean()+ba.mean())/2
    return np.array([score,hd95,assd])

# %%
for j,name in enumerate(methods):
    if name in compare:
        print(name, "的两个方向")
    m = metrics(data["prediction"][v,j], data["wall"][v], data["spacing"][v], name in compare)
    print(name, " Dice / HD95 mm / ASSD mm", np.round(m,4))
    np.testing.assert_allclose(m,data["frame_scores"][v,j],atol=1e-6)

# %% [markdown]
# ## 在同一次检查上相减
#
# 下表每个指标依次列出标定、学习模型和后者减前者。前两行的减法与表尾的平均差采用同一方向。
#
# 默认 A3C 表里，第 20 行的检查 5970 包含第 138 帧。先比较这一行和单帧的 Dice 变化方向，再看 31 次检查的平均差。

# %%
selected = data["cohort_view"] == view
pairs = data["cohort"][selected]
exam_ids = data["cohort_exam"][selected]
first, second = [methods.index(m) for m in compare]
print(view, len(pairs), "次检查。每项按", compare[0], "、", compare[1], "、后者减前者 排列")
print("序号　检查　Dice　　　　　　　　　HD95 (mm)　　　　　　　 ASSD (mm)")
for j, pair in enumerate(pairs, 1):
    values = []
    for a, b in zip(pair[first], pair[second]):
        values.append(f"{a:.4f} {b:.4f} {b-a:+.4f}" if np.isfinite([a,b]).all() else "无记录")
    print(f"{j:2d}　{exam_ids[j-1][-4:]}　" + "　".join(values))
gaps = pairs[:, second] - pairs[:, first]
if np.isfinite(gaps[:, :2]).all():
    print("Dice 和 HD95 差都小于零的检查数", ((gaps[:, 0] < 0) & (gaps[:, 1] < 0)).sum())
    print("检查数　HD95 降低　HD95 升高")
    for label, group_mask in [("Dice 提高", gaps[:,0]>0), ("Dice 降低", gaps[:,0]<0)]:
        print(label, (group_mask & (gaps[:,1]<0)).sum(), (group_mask & (gaps[:,1]>0)).sum())
    print("至少一项持平", ((gaps[:,0]==0) | (gaps[:,1]==0)).sum())
print("各切面汇总，按上表顺序列出两个均值、平均差和配对区间")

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
        print(f"{name}　{group[:,idx2,k].mean():.3f} / {group[:,idx1,k].mean():.3f}, 差 {diff[:,k].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")

# %% [markdown]
# 保留第 138 帧的双图。图注先写白圈的距离和整帧 Dice，接着写检查 5970 的两项 Dice 分数，最后写 A3C 队列的 Dice 差、HD95 差和各自的配对区间。
