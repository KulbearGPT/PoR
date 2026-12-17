# %% [markdown]
# # 第 6 课　消融实验与全因子设计
#
# **模型的提升究竟来自结构设计，还是额外的监督？**
#
# 只换心肌输出方式，比较短训三帧与完整实验的结果。最后用四个条件的分数做一张表，解释两列输出差的变化。
#
# 从课页下载 cases.npz、features.npz、paired-results.npz。在本机，把数据和笔记本放在同一目录。在 Colab 打开笔记本，出现文件选择框时选齐这些数据文件。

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
# ## 准备图像与解码器
#
# 下面沿用第四课的模型。运行到 `band` 定义结束，程序已按行号配好图像与冻结特征。`source` 是 CAMUS 训练图，`target` 是设备训练图，`held` 留给最后评分。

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
# 行号对齐同一帧的图像、五帧观测和毫米距离，网络输入里没有参考描线。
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

# %% [markdown]
# ## 两种心肌输出
#
# 两组用相同的七通道输出层。直接输出读取像素分数，结构化输出用内缘位置、带宽和开口算分。两组都学内缘距离。

# %%
WIDTH = 14.232
class Matched(VirtualObserver):
    def __init__(self):
        super().__init__(WIDTH)
        self.fields=nn.Conv2d(16,7,1)
        nn.init.zeros_(self.fields.weight)
        nn.init.zeros_(self.fields.bias)

    def forward(self,im,pri,tok,coords,arm):
        coords=coords.float() if arm!="direct" else torch.zeros_like(coords,dtype=torch.float32)
        raw=torch.cat((im.float()/255,pri.float()/6,coords/16),1)
        def up(x,size):return F.interpolate(x,size=(size,size),mode="bilinear",align_corners=False)
        z=self.low(torch.cat((up(self.visual(tok.float()),48),up(raw,48)),1))
        z=self.mid(torch.cat((up(z,96),up(raw,96)),1))
        z=self.high(torch.cat((up(z,256),raw),1))
        move,spread,thick,gate,appearance,native_logit,direct=self.fields(z).float().unbind(1)
        mu=coords[:,0]+move
        scale=.25+F.softplus(spread)
        gate=gate+F.max_pool2d(pri[:,1:2].float(),17,1,8)[:,0]/3
        state=(mu,scale,thick,gate,appearance)
        o,lw,b=self.protocol.unbind()
        inner,wall=self.observe(state,o,lw.clamp(-2,4).exp(),b)
        pred=wall if arm.startswith("structure") else direct+pri[:,1].float()
        return -mu/scale,inner,native_logit+pri[:,1].float(),pred,mu

# %% [markdown]
# ## 先复现加固定带的一列
#
# 默认 `fixed = True`，两组都增加宽 14.232 毫米的训练带，使用同一份取样表各训练 16 步。下面的差值都按结构化输出减直接输出计算。

# %%
fixed = True  # 改成 False，重复同一个输出结构对比
pair = ("reg_fixed", "structure_fixed") if fixed else ("reg","structure")
steps = 16
seed = 42
rng = np.random.default_rng(seed)
schedule = [(int(rng.choice(source)), int(rng.choice(target))) for _ in range(steps)]

def fit_cell(arm):
    torch.manual_seed(seed)
    net = Matched().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    for s, t in schedule:
        rows = [s, t]
        cavity, dev_cavity, manual, wall, mu = net(*inputs(rows), arm)
        true_c = labels(rows, "cavity")
        true_w = labels(rows, "wall")
        loss = seg(cavity[0], true_c[0]) + seg(dev_cavity[1], true_c[1]) + seg(manual[0], true_w[0]) + seg(wall[1], true_w[1])
        near = field[rows].abs() < 18
        target_d = torch.stack([field[s], field[t] + net.protocol[0]])
        loss = loss + F.smooth_l1_loss(mu[near], target_d[near]) / 12
        if arm.endswith("_fixed"):
            loss = loss + seg(wall[0], band([s], 0., WIDTH)[0])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.)
        opt.step()
    with torch.no_grad():
        return (net(*inputs(held), arm)[3] > 0).cpu().numpy()

control, treatment = (fit_cell(arm) for arm in pair)

# %%
ref = cases["wall"][idx[held]]
local_delta = np.array([dice(b,y)-dice(a,y) for a,b,y in zip(control,treatment,ref)])
print("检查　直接输出　结构化输出　后者减前者")
for e, a, b, y, delta in zip(cases["exam"][idx[held]], control, treatment, ref, local_delta):
    print(f"{str(e)[-4:]}　{dice(a,y):.5f}　{dice(b,y):.5f}　{delta:+.5f}")
print("本次短训平均差", round(local_delta.mean(), 4))
for j, row in enumerate(held):
    i = idx[row]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.5))
    for ax, mask, name in zip(axes, [control[j], treatment[j]], list(pair)):
        overlay(ax, cases["image"][i], mask, ref[j])
        ax.set_title(f"{name} · {dice(mask, ref[j]):.4f}")
    fig.suptitle(f"{str(cases['exam'][i])[-4:]} · frame {cases['frame'][i]}")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 查完整实验的四格表
#
# 先对照相同监督下的短训与完整实验。六例预算下，左列的差是 C − A，右列是 D − B。程序用同一训练组、同一次检查的四个分数计算两列之差，再按检查重抽。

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
paper_delta = paper_comparison(pair[1],pair[0],6)
print("本次减去六组平均", round(local_delta.mean()-paper_delta.mean(),4))
for b in [1,3,6]:
    j=list(archive["budgets"]).index(b)
    print("预算", b, "次检查。上行直接输出，下行结构化输出。左列仅真实标注，右列另加固定带")
    print(np.round([[archive[k][j].mean() for k in row] for row in
                    [("reg","reg_fixed"),("structure","structure_fixed")]],4))
without = paper_comparison("structure","reg",6)
with_fixed = paper_comparison("structure_fixed","reg_fixed",6)
interaction = with_fixed - without
print("两种输出差随监督改变了多少", interaction.mean().round(4), "配对区间", interval(interaction).round(4))
print("平均输出差", round((with_fixed.mean()+without.mean())/2, 4))
print("六例预算，完整系统减另一套直接输出模型")
paper_comparison("joint","direct",6)
print("一例预算，固定带，输出结构的预设比较")
primary = paper_comparison("structure_fixed","reg_fixed",1)
print("整个区间落在等效界 ±0.005 内　", np.all(np.abs(interval(primary)) < .005))

# %% [markdown]
# 保留六例预算下的四格表，附上两列各自的输出差和交互差区间。后面另列的完整系统比较和一例等效比较使用不同条件。
