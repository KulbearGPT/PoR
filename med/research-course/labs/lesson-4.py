# %% [markdown]
# # 第 4 课　让解码器决定哪里该厚、哪里该收住
#
# 课前问题：如果只想把心尖一小段的外缘向外推，保持两侧壁和瓣口原样，上一课的三个数能指定这个位置吗？
#
# 从课页下载 cases.npz、features.npz、decoder-weights.npz。在本机，把数据和笔记本放在同一目录。在 Colab 打开笔记本，出现文件选择框时选齐这些数据文件。
#
# 课前阅读：[DINOv2 论文图 1](https://arxiv.org/pdf/2304.07193#page=2)。DINOv2 看当前帧，提供外观特征；冻结的 ConvLSTM 看截至当前帧的一段视频，给出已有的腔室和心肌预测。试着在图上圈出一段想单独调整的壁。

# %% [markdown]
# 写下只想移动心尖一段时，上一课受什么限制。先重放论文权重，然后在 Colab 的 GPU 运行时给新解码器做短训。

# %%
我的解释 = ""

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
# 以下是论文解码器的可执行定义。阅读从 state() 的 mu、native_width、gate 三行开始。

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
# 行号对齐同一帧的图像、五帧观测和毫米距离；网络输入里没有参考描线。
def inputs(rows):
    def tensor(a): return torch.as_tensor(a, device=device)
    return (tensor(cases["image"][idx[rows], None]), tensor(cache["priors"][rows]),
            tensor(cache["tokens"][rows]), tensor(cache["coords"][rows]))
paper = VirtualObserver(14.232).to(device)
paper.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
paper.eval()
print(device, "· 当前帧外观网格", cache["tokens"].shape[1:], "· 时间路径示例", cache["route"][0])

# %% [markdown]
# 同一张图分别按人工协议和设备协议读出。中间一格按各处的局部宽度画。右格换成全圈共用的设备宽度，同时应用设备的偏移和开口偏置。这一帧只有设备参考，叠在右格。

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
print(f"设备画法的公共宽度 {float(paper.protocol[1].clamp(-2,4).exp().detach()):.2f} mm")
fig, axs = plt.subplots(1, 3, figsize=(10, 3.5))
overlay(axs[0], cases["image"][i], state[0][0].cpu().numpy() <= 0, cases["cavity"][i])
overlay(axs[1], cases["image"][i], manual[0].cpu().numpy() > 0)
overlay(axs[2], cases["image"][i], machine[0].cpu().numpy() > 0, cases["wall"][i])
for ax, title in zip(axs, ["Estimated cavity", "Manual readout", "Device readout + reference"]): ax.set_title(title)
plt.tight_layout()
plt.show()

# %% [markdown]
# 现在从头训练同结构解码器。本课每个训练检查取一帧，同时监督心室腔和壁。上面用过的论文权重只用于重放。

# %%
# 修改 steps 可看同一训练过程中轮廓怎么移动。每步取一张 CAMUS 和一张 EchoXFlow。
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
# 在第 38 帧上指出两种画法的外缘从哪里分开。从三行输出中找出 Dice 变化最小的一例。在这例的第三幅图挑一小段，看青色新增或粉色移出的像素落在哪里，再回到前两幅图核对它和橙色参考的关系。
