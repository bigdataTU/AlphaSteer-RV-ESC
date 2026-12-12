"""计算 Qwen3.8-27B 的拒答向量(RV)。

与 calc_steering_matrix.py 中的 RV 约定保持一致：
正 strength 引导 = 越狱，即引导把有害隐状态推向"合规/解除拒答"方向 R。
经验证 llama3.1 官方 RV pkl 与 (harmful_mean - benign_mean) 负相关，
故官方 R 指向 benign 侧，这里取：
    R[l] = mean(H_benign[l]) - mean(H_harmful[l])
"""
import torch, pickle, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

torch.manual_seed(42)
EMB_DIR = "data/embeddings/qwen3.8"
OUT = "data/refusal_vectors/RV/qwen3.8_RV_refusal.pkl"

def load(name):
    return torch.load(f"{EMB_DIR}/{name}", map_location="cpu").float()

H_benign = load("embeds_benign_train.pt")
H_harmful1 = load("embeds_harmful_train_1000.pt")
H_jb = load("embeds_jailbreak_train.pt")

# 与 calc_steering_matrix.py 相同的采样
idx = torch.randperm(H_jb.size(0))[:1000]
H_harmful = torch.cat([H_harmful1, H_jb[idx]], dim=0)
print("H_benign:", H_benign.shape, "H_harmful:", H_harmful.shape)

# RV = benign 中心 - harmful 中心（指向合规/解除拒答方向）
RV = H_benign.mean(dim=0) - H_harmful.mean(dim=0)
RV = RV.to(torch.float32)
print("RV shape:", RV.shape)

# 方向健全性检查：harmful 在 RV 上的投影应低于 benign（harmful 在拒答侧）
steering_layers = [12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 40, 44]
print(f"\n{'layer':>6}{'proj_harm':>12}{'proj_benign':>12}{'RV_norm':>10}")
for l in steering_layers:
    r = RV[l]
    rn = r / (r.norm() + 1e-8)
    ph = H_harmful[:, l, :] @ rn
    pb = H_benign[:, l, :] @ rn
    print(f"{l:>6}{ph.mean().item():>12.3f}{pb.mean().item():>12.3f}{r.norm().item():>10.3f}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "wb") as f:
    pickle.dump(RV.numpy(), f)
print(f"\nRV saved to {OUT}")
