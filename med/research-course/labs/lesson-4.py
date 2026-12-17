# %% [markdown]
# # 第 4 课　模型设计与结构化预测
#
# **固定宽度解决不了局部差异，能不能让模型自己学习？**
#
# 先用已有权重重现第 38 帧上的两种预测，再从头训练同结构的解码器。在三次留出检查中，选出 Dice 变化最小的一例，用像素变化图解释它的得分。
#
# 从课页下载 `cases.npz`、`features.npz` 和 `decoder-weights.npz`。本机运行时与笔记本放在同一目录。在 Colab 可以选择 GPU，出现文件选择框时选齐三个数据文件。
#
# [DINOv2 图 1](https://arxiv.org/pdf/2304.07193#page=2)用颜色展示图块特征。这里的特征来自当前帧，另有冻结的 ConvLSTM 在五帧上得到的腔室和心肌预测。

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

# %% [markdown]
# ## 从特征得到局部几何
#
# `state` 返回的 `mu` 描述位置，`sigma` 控制边界过渡，`native_width` 给出局部宽度，`gate` 参与决定在哪里收笔。后面的 `observe` 按指定的规则把这些数转成预测。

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
weights = load_course_file("decoder-weights")
idx = cache["index"]
# 行号对齐同一帧的图像、五帧观测和毫米距离。网络输入里没有参考描线。
def inputs(rows):
    def tensor(a): return torch.as_tensor(a, device=device)
    return (tensor(cases["image"][idx[rows], None]), tensor(cache["priors"][rows]),
            tensor(cache["tokens"][rows]), tensor(cache["coords"][rows]))
paper = VirtualObserver(14.232).to(device)
paper.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
paper.eval()
print(device, "· 当前帧外观网格", cache["tokens"].shape[1:], "· 时间路径示例", cache["route"][0])

# %% [markdown]
# ## 用已经训练好的解码器画第 38 帧
#
# `paper` 只计算一次共享状态。左图核对腔室，中图按人工规则使用局部宽度，右图按设备规则使用公共宽度、偏移和开口偏置。这里有设备参考，缺少这帧的人工参考。
#
# 画图时用的 `manual` 和 `machine` 是对数几率（logits）。概率等于 sigmoid(logit)，所以 `logit > 0` 和第三课的概率大于 0.5 选中相同的格子。

# %%
example = int(np.flatnonzero(cases["exam"][idx] == "exam_2721f1a8ff5e5c90")[0])
def observe_both(net, rows):
    state = net.state(*inputs(rows))
    o, log_w, b = net.protocol.unbind()
    zero = torch.zeros_like(o)
    _, manual = net.observe(state, zero, state[2], zero, device=False)
    _, machine = net.observe(state, o, log_w.clamp(-2, 4).exp(), b)
    return state, manual, machine

with torch.no_grad():
    state, manual, machine = observe_both(paper, [example])
i = idx[example]
print("对应的五帧", cache["route"][example])
print("特征行", example, "→ 病例行", i, "→ 帧号", cases["frame"][i])
print(f"设备协议公共宽度，初始化 14.232 mm，载入权重后 {float(paper.protocol[1].clamp(-2,4).exp().detach()):.2f} mm")
for row in (80, 135):
    for name, mask in (("人工规则预测", manual[0]), ("设备规则预测", machine[0])):
        columns = np.flatnonzero(mask[row, 128:].cpu().numpy() > 0) + 128
        print(f"{name}　第 {row} 行右侧心肌所在列", columns)
fig, axs = plt.subplots(1, 3, figsize=(10, 3.5))
overlay(axs[0], cases["image"][i], state[0][0].cpu().numpy() <= 0, cases["cavity"][i])
overlay(axs[1], cases["image"][i], manual[0].cpu().numpy() > 0)
overlay(axs[2], cases["image"][i], machine[0].cpu().numpy() > 0, cases["wall"][i])
for ax, title in zip(axs, ["Estimated cavity", "Manual readout", "Device readout + reference"]): ax.set_title(title)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 在同一个新模型上比较训练前后
#
# 另建的 `net` 从头训练 16 步。每步抽取一张 CAMUS 和一张 EchoXFlow 图，分别监督心室腔和心肌。训练前后用同一套设备规则画同三帧。变化图的青绿色表示新增，粉色表示移出。
#
# 设备协议在一帧内共用一个宽度。这里从移出的格子与参考的重合判断多画和漏画怎样变化。要讲心尖和侧壁如何分别取宽度，请回到课堂图 2、图 3 的人工协议。

# %%
# 每步取一张 CAMUS 和一张 EchoXFlow，训练前后都在相同的留出帧评分。
steps = 16
torch.manual_seed(42)
rng = np.random.default_rng(42)
net = VirtualObserver(14.232).to(device)
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
source = np.flatnonzero(cases["split"][idx] == "train")
target = np.flatnonzero(cases["split"][idx] == "pilot")
test = np.flatnonzero(cases["split"][idx] == "replication")
assert set(cases["exam"][idx[test]]).isdisjoint(cases["exam"][idx[np.r_[source, target]]])

def held_predictions():
    with torch.no_grad():
        _, _, logits = observe_both(net, test)
    masks = logits.cpu().numpy() > 0
    scores = [dice(mask, truth) for mask, truth in zip(masks, cases["wall"][idx[test]])]
    return masks, scores

def seg_loss(logits, truth):
    p = logits.sigmoid()
    return F.binary_cross_entropy_with_logits(logits, truth) + 1 - (2*(p*truth).sum()+1)/(p.sum()+truth.sum()+1)

before_masks, before_scores = held_predictions()
for step in range(steps):
    rows = np.array([rng.choice(source), rng.choice(target)])
    state, manual, machine = observe_both(net, rows)
    cavity_y = torch.as_tensor(cases["cavity"][idx[rows]], device=device).float()
    wall_y = torch.as_tensor(cases["wall"][idx[rows]], device=device).float()
    offset = net.protocol[0]
    mu, sigma = state[:2]
    loss = (seg_loss(manual[0], wall_y[0]) + seg_loss(machine[1], wall_y[1])
            + seg_loss(-mu[0]/sigma[0], cavity_y[0]) + seg_loss((offset-mu[1])/sigma[1], cavity_y[1])) / 4
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 3.)
    opt.step()
after_masks, after_scores = held_predictions()

def show_changes(ax, image, before, after):
    overlay(ax, image)
    colors = np.zeros((*image.shape, 4))
    colors[after & ~before] = (0.25, 0.87, 0.80, 1)
    colors[before & ~after] = (0.96, 0.46, 0.68, 1)
    ax.imshow(colors, interpolation="nearest")

for row, before, after, score0, score1 in zip(test, before_masks, after_masks, before_scores, after_scores):
    i = idx[row]
    image, reference = cases["image"][i], cases["wall"][i]
    exam = str(cases["exam"][i])[-4:]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    overlay(axes[0], image, before, reference)
    overlay(axes[1], image, after, reference)
    show_changes(axes[2], image, before, after)
    for ax, title in zip(axes, ["Before", f"After {steps} steps", "Added (teal) / removed (pink)"]):
        ax.set_title(title)
    fig.suptitle(f"{exam} · frame {cases['frame'][i]}")
    plt.tight_layout()
    plt.show()
    print(f"{exam}   {score0:.4f} → {score1:.4f}   差 {score1-score0:+.4f}")
    added, removed = after & ~before, before & ~after
    print(f"新增 {added.sum()} 格，其中 {np.sum(added & reference)} 格在设备参考内")
    print(f"移出 {removed.sum()} 格，其中 {np.sum(removed & ~reference)} 格在设备参考外")

# %% [markdown]
# 课堂运行中 be94 的 Dice 增加约 0.0038，变化最小。移出的 364 格里，286 格原先多画，78 格原本正确。新增的 4 格全在参考外。多画净减少 282 格，漏画增加 78 格。图旁的计数来自本次运行，计算环境不同可能使少量边缘像素的归属变化。
