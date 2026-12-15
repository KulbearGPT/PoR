# %% [markdown]
# # 第 5 课　只有腔室描线，怎么教模型画心肌？
#
# [课前阅读](https://echonet.github.io/dynamic/)。读 EchoNet-Dynamic 数据说明中 Tracings 一段。ED 和 ES 的坐标描的是哪条边？在笔记里画一个箭头，指向能由这组坐标确定的那一侧。
#
# 只给你腔室描线和一把毫米尺，生成的心肌带里，哪条边有医生的依据，哪条边由你指定？
#
# 从课页下载 cases.npz、features.npz、paired-results.npz。在本机，把数据和笔记本放在同一目录。在 Colab 打开笔记本，出现文件选择框时选齐这些数据文件。

# %% [markdown]
# 先把判断写在下一格。后面三张图都取自 CAMUS 的同一帧，先预测把宽度改大时哪条边会移动。

# %%
我的判断 = ""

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
"""A shared uncertain distance field observed through a specified physical wall interval."""
import math
import torch
from torch import nn
from torch.nn import functional as F

def block(inputs,outputs):
    return nn.Sequential(nn.Conv2d(inputs,outputs,3,padding=1),nn.GroupNorm(4,outputs),nn.SiLU(),
                         nn.Conv2d(outputs,outputs,3,padding=1),nn.GroupNorm(4,outputs),nn.SiLU())





class VirtualObserver(nn.Module):
    def __init__(self,width_mm,flexible=False):
        super().__init__()
        self.visual=nn.Sequential(nn.Conv2d(384,48,1),nn.GroupNorm(4,48),nn.SiLU())
        self.low=block(53,48);self.mid=block(53,24);self.high=block(29,16)
        self.fields=nn.Conv2d(16,5,1)
        nn.init.zeros_(self.fields.weight);nn.init.zeros_(self.fields.bias)
        self.flexible=flexible
        if flexible:
            self.residual=nn.Sequential(nn.Conv2d(8,12,1),nn.SiLU(),nn.Conv2d(12,1,1))
            nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)
        self.protocol=nn.Parameter(torch.tensor([0.,math.log(width_mm),0.]))

    def state(self,image,priors,tokens,coords):
        raw=torch.cat((image.float()/255,priors.float()/6,coords.float()/16),1)
        def up(x,s):return F.interpolate(x,size=(s,s),mode="bilinear",align_corners=False)
        low=self.low(torch.cat((up(self.visual(tokens.float()),48),up(raw,48)),1))
        middle=self.mid(torch.cat((up(low,96),up(raw,96)),1))
        high=self.high(torch.cat((up(middle,256),raw),1))
        move,spread,thickness,gate,appearance=self.fields(high).float().unbind(1)
        inside,union=coords.float().unbind(1)
        mu=inside+move
        sigma=.25+F.softplus(spread)
        native_width=F.softplus((inside-union).clamp_min(0)+thickness)
        gate=gate+F.max_pool2d(priors[:,1:2].float(),17,stride=1,padding=8)[:,0]/3
        return mu,sigma,native_width,gate,appearance

    def observe(self,state,offset,width,gate_bias,device=True):
        mu,sigma,native,gate,appearance=state
        a=(offset-mu)/sigma
        b=(offset+width-mu)/sigma
        aperture=gate+gate_bias
        # F(b)-F(a) = sigmoid(b) sigmoid(-a) (1-exp(a-b)).
        # This expression retains finite gradients for distant pixels.
        logp=F.logsigmoid(b)+F.logsigmoid(-a)+torch.log(-torch.expm1(-(width/sigma).clamp_min(1e-5)))+F.logsigmoid(aperture)
        logits=logp-torch.log(-torch.expm1(logp.clamp_max(-1e-6)))
        if device and self.flexible:
            cues=torch.stack((a.clamp(-10,10),b.clamp(-10,10),aperture,appearance,native/12,
                               width.expand_as(mu)/12,sigma,offset.expand_as(mu)/4),1)
            logits=logits+self.residual(cues)[:,0].float()
        return a,logits

# %%
import torch
from torch.nn import functional as F
torch.set_num_threads(2)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cache = load_course_file("features")

idx = cache["index"]
# 行号对齐同一帧的图像、五帧观测和毫米距离；网络输入里没有参考描线。
def inputs(rows):
    def tensor(a): return torch.as_tensor(a, device=device)
    return (tensor(cases["image"][idx[rows], None]), tensor(cache["priors"][rows]),
            tensor(cache["tokens"][rows]), tensor(cache["coords"][rows]))

# %%
source = np.flatnonzero(cases["split"][idx] == "train")
target = np.flatnonzero(cases["split"][idx] == "pilot")
held = np.flatnonzero(cases["split"][idx] == "replication")
assert set(cases["exam"][idx[held]]).isdisjoint(cases["exam"][idx[np.r_[source, target]]])
def labels(rows, name):
    return torch.as_tensor(cases[name][idx[rows]], device=device).float()

def seg(logit, truth):
    p = logit.sigmoid()
    return F.binary_cross_entropy_with_logits(logit, truth) + 1 - (2*(p*truth).sum()+1)/(p.sum()+truth.sum()+1)

def signed(c, mm):
    return edt(~c, sampling=mm) - edt(c, sampling=mm)

# 每个样本只用腔室和行列间距生成毫米距离。用腔室最下行裁去其下方的带。
cavities = cases["cavity"][idx]
dd = np.stack([signed(c, mm) for c, mm in zip(cavities, cases["spacing"][idx])])
field = torch.as_tensor(dd, device=device, dtype=torch.float32)
last = np.array([np.nonzero(c)[0].max() for c in cavities])
support = torch.as_tensor(np.arange(dd.shape[1])[None, :, None] <= last[:, None, None], device=device)
def band(rows, offset, width):
    return ((field[rows] > offset) & (field[rows] <= offset + width) & support[rows]).float()

# %%
i = int(source[3])
fig, axes = plt.subplots(1, 3, figsize=(9, 3))
c = cavities[i]
for ax, width in zip(axes[:2], [5.,12.]):
    mask = band([i], 0, width)[0].cpu().numpy().astype(bool)
    overlay(ax, cases["image"][idx[i]], mask, c)
    truth = cases["wall"][idx[i]]
    print(f"{width:g} mm：带内 {mask.sum()}，与人工重合 {(mask & truth).sum()}，多画 {(mask & ~truth).sum()}")
    ax.set_title(f"{width:g} mm")
overlay(axes[2], cases["image"][idx[i]], cases["wall"][idx[i]], c)
axes[2].set_title("Manual wall")
plt.tight_layout()
plt.show()

# %% [markdown]
# 开关两边看同样的图和腔室。六位 CAMUS 训练患者分两半：前三位提供腔和壁，后三位在训练中只露出腔。两组在前三位上都画合成带；实验组另外在后三位上画。设备检查和优化步相同。运行两次短训构成一次配对。

# %%
# 更改随机种子或步数时，两组都沿用同一张取样表。
steps = 18
seed = 42
rng = np.random.default_rng(seed)
schedule = [(int(rng.choice(source[:3])), int(rng.choice(source[3:])), int(rng.choice(target)),
             float(rng.uniform(-2., 2.)), float(rng.uniform(5., 9.)), float(rng.uniform(11., 16.)))
            for _ in range(steps)]
def fit_cavity_experiment(extra_targets):
    torch.manual_seed(seed)
    net = VirtualObserver(14.232).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    for manual, hidden, equipment, offset, narrow, wide in schedule:
        rows = [manual, hidden, equipment]
        state = net.state(*inputs(rows))
        o, logw, b = net.protocol.unbind()
        zero = o.new_zeros(())
        _, native = net.observe(state, zero, state[2], zero, device=False)
        inner, device_wall = net.observe(state, o, logw.exp(), b)
        loss = (seg(-state[0][:2]/state[1][:2], labels(rows[:2], "cavity"))
                + seg(native[0], labels([manual], "wall")[0])
                + seg(inner[2], labels([equipment], "cavity")[0])
                + seg(device_wall[2], labels([equipment], "wall")[0]))
        for w in (narrow, wide):
            _, drawn = net.observe(state, o.new_tensor(offset), o.new_tensor(w), zero)
            loss = loss + .5 * seg(drawn[0], band([manual], offset, w)[0])
            if extra_targets:
                loss = loss + .5 * seg(drawn[1], band([hidden], offset, w)[0])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.)
        opt.step()
    with torch.no_grad():
        state = net.state(*inputs(held))
        o, logw, b = net.protocol.unbind()
        prediction = net.observe(state, o, logw.exp(), b)[1] > 0
    return prediction.cpu().numpy()

control = fit_cavity_experiment(False)
treatment = fit_cavity_experiment(True)

# %%
ref = cases["wall"][idx[held]]
local_delta = np.array([dice(b,y)-dice(a,y) for a,b,y in zip(control,treatment,ref)])
print("检查　原有监督　增加训练带　后者减前者")
for e, a, b, y, delta in zip(cases["exam"][idx[held]], control, treatment, ref, local_delta):
    print(f"{str(e)[-4:]}　{dice(a,y):.5f}　{dice(b,y):.5f}　{delta:+.5f}")
print("本次短训平均差", round(local_delta.mean(), 4))
for j, row in enumerate(held):
    i = idx[row]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.5))
    for ax, mask, name in zip(axes, [control[j], treatment[j]], ["No extra bands", "Extra bands"]):
        overlay(ax, cases["image"][i], mask, ref[j])
        ax.set_title(f"{name} · {dice(mask, ref[j]):.4f}")
    fig.suptitle(f"{str(cases['exam'][i])[-4:]} · frame {cases['frame'][i]}")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# 先写一句只看这次短训时你会下的结论。接下来打开论文的全部配对结果。论文中新增的带来自 EchoNet 描线；课堂用 CAMUS 的遮盖练习代替这个来源。

# %%
单次结论 = ""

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
    print(f"{budget} 例 {left} 减 {other_budget or budget} 例 {right}")
    differences = archive[left][a] - archive[right][b]
    lo, hi = interval(differences)
    print("六组各自的配对差", np.round(differences.mean(axis=1), 4))
    print(f"平均 {differences.mean():+.4f}，检查配对 95% 区间 [{lo:+.4f}, {hi:+.4f}]")
    return differences

# %%
# 固定第 1 个训练组，先在同一检查上减，再沿 24 次检查求平均。
budget_index = list(archive["budgets"]).index(6)
before = archive["no_echo_virtual"][budget_index, 0]
after = archive["joint"][budget_index, 0]
print("第 1 组　留出检查序号　原有监督　增加训练带　后者减前者")
for j, (a, b) in enumerate(zip(before, after), 1):
    print(f"{j:2d}　{a:.5f}　{b:.5f}　{b-a:+.5f}")
print(f"第 1 组平均差 {(after-before).mean():+.5f}")
paper_delta = paper_comparison("joint", "no_echo_virtual", 6)
print("24 次检查中，训练组平均配对差为正的次数", (paper_delta.mean(axis=0) > 0).sum())
print("短训差减去论文六组平均差", round(local_delta.mean() - paper_delta.mean(), 4))
for b in [1,3]:
    print("预算", b)
    paper_comparison("joint","no_echo_virtual",b)

# %% [markdown]
# 用前两行核对减法。再比较课堂三帧和论文 24 次检查的平均差。六例档有三个不同的初始化，每个结果在六组里各出现两次。
