# Ctrl-World 世界模型：历史帧、当前帧与动作条件说明

本文档整理自对代码与训练配置的讨论，便于理解默认 `num_history=6`、`num_frames=5` 时的数据流、损失与自回归 rollout。

---

## 1. 默认参数从哪里来

- 训练命令若未传入 `--num_history` / `--num_frames`，则使用 `config.py` 中的默认值：
  - `num_history = 6`
  - `num_frames = 5`
- `ctrl_world/scripts/train_wm.py` 的 CLI 已暴露 `num_history`、`num_frames`，可直接通过命令行覆盖。

---

## 2. 「6 历史 + 5 帧」实际在说什么

**不是**「6 个历史帧 → 预测 5 个纯未来帧」的简单切分。

更准确的说法是：

| 语义 | 帧数 | 说明 |
|------|------|------|
| 历史视觉 | 6 | `latents[:, :num_history]` |
| 当前视觉锚点 | 1 | `frame_now`，即 `latents[:, num_history]` |
| 后续视觉 | 4 | `num_frames - 1`，在 `frame_now` 之后按时间步采样 |

因此从「未知量」角度：**已知 6 帧历史 + 1 帧当前，模型目标窗口里还包含当前帧本身，并再预测后面 4 帧**。  
代码里 `num_frames=5` 表示**目标段总长度为 5**，其中**第 1 帧就是当前时刻**。

数据构造见 `dataset/dataset_droid_exp33.py`：先向前取 `num_history` 个索引，再追加 `frame_now`，再向后取 `1 .. num_frames-1` 步。

---

## 3. 为什么当前帧也在「要预测」的窗口里

- 任务被建模为：**给定历史 + 当前观测，生成以当前时刻为起点的短视频片段**（与 SVD / img2video「条件图 + 视频段」的范式一致）。
- 当前帧既是条件（`current_img` 复制到各帧的 channel 条件），也出现在目标 latent 序列中；损失对 `latents[:, num_history:]` 整段计算，**包含当前帧**。
- `models/ctrl_world.py` 里注释写 `only calculate loss on future frames`，但实现上切片是 `[:, num_history:]`，**语义上包含当前帧**；应以实现为准。
- 工程收益：窗口统一、rollout 拼接简单、少做「首帧已知 / 未来未知」的分支。

当前帧条件会加小幅随机噪声（约 0～0.2），相当于带重建/对齐约束，而非无意义重复。

---

## 4. 历史不足 6 帧时怎么办

**训练（Dataset）**

- 历史索引若小于 0，会被 `np.clip(rgb_id, 0, frame_len)` 裁到 0，**用最早可用帧重复补齐**。
- 另有随机：`skip_his` 有 15% 概率为 0，历史步长塌缩，多帧会退化为相近/重复时间索引。

**Rollout**

- 初始化时用第一帧 latent / 位姿反复填满历史 buffer（例如 `rollout_interact_pi.py` 里对 `his_cond`、`his_eef` 的循环 append）。

结论：**不会因历史短而报错，而是用边界帧重复填充。**

---

## 5. 动作条件：帧数与含义

### 5.1 动作张量长度

World model 每次使用的动作序列长度为：

```text
num_history + num_frames  （默认 6 + 5 = 11）
```

在 `models/ctrl_world.py` 中 `Action_encoder2` 的 `action_num` 即为此值。

### 5.2 动作语义

数据里 `action` 来自 `cartesian_position` 与 `gripper_position` 拼接（7 维），**与视频帧索引对齐**，是**位姿/夹爪状态序列**，不是狭义的「控制增量指令」。

### 5.3 与视觉的对齐

- 前 6 个 token：与 6 个历史视觉帧时刻对齐（由 `state_id` 与 `rgb_id` 同构得到）。
- 后 5 个 token：与目标窗口 `[当前, 未来1, …, 未来4]` 对齐。

### 5.4 是否跳帧（libero_spatial 转换链路）

是的，存在两层“跳帧”：

- **转换脚本锚点层**（`ctrl_world/scripts/convert_libero_spatial_to_ctrlworld.py`）
  `train_sample.json` / `val_sample.json` 里的 `frame_ids` 按 `range(0, video_length, sample_stride)` 生成。  
  因此当 `sample_stride > 1` 时，候选 `frame_now` 本身就是稀疏采样的。

- **训练取窗层**（`dataset/dataset_droid_exp33.py`）  
  在 `__getitem__` 中并不是连续取帧，而是随机步长：
  - `skip = random.randint(1, 2)`（用于当前后的未来段）
  - `skip_his = skip * 4`，且有 15% 概率置为 `0`（历史段退化为重复帧）
  - 历史（含当前）索引：`[frame_now - i*skip_his for i=num_history..1] + [frame_now]`
  - 未来索引：`[frame_now + i*skip for i=1..num_frames-1]`
  - 最后用 `np.clip` 做边界裁剪。

所以默认 `num_history=6, num_frames=5` 时，历史段通常是按 `4` 或 `8` 的间隔向前取（并非连续 1 帧），且少量样本会出现历史全重复（`skip_his=0`）。

---

## 6. 自回归 Rollout：带动作的滑动窗口

### 6.1 视频窗口

默认 `pred_step = 5`，与 `num_frames` 一致。相邻交互步使用：

```text
start_id = i * (pred_step - 1)
end_id   = start_id + pred_step
```

因此相邻两轮窗口**重叠 1 帧**（上一轮最后一帧 = 下一轮第一帧锚点）。每轮在时间上实际**新推进 4 帧**视频（若保持当前默认）。

### 6.2 动作在每一轮

- **Replay**：`cartesian_pose = eef_gt[start_id:end_id]`，长度 `pred_step`；与 `history_idx` 抽出的历史位姿拼接，总长 `num_history + num_frames`（11）。
- **Interact + Policy**：Policy 内部轨迹更密，再按 `policy_skip_step` 下采样得到 `pred_step` 个位姿点（默认仍为 5），同样与 6 个历史位姿拼成 11 维输入。

### 6.3 历史索引 `history_idx`

Rollout 中 6 个「历史」**不一定是时间上连续的最近 6 帧**，而是从 buffer 里按 `history_idx` 抽样（默认如 `[0,0,-12,-9,-6,-3]`）。  
部分脚本（如 `rollout_replay_traj.py`）里仍有**写死**的 `history_idx`，改 `num_history` 时需一并检查。

---

## 7. 若改为例如「8 + 8」需要同步什么（概要）

- 在 `config.py`（及 eval 用的 `config_eval.py`）中修改 `num_history`、`num_frames`。
- 数据集切片逻辑已参数化，但历史时间跨度（如 `skip_his`）是否仍合适需人工权衡。
- Rollout：`pred_step` 是否与新的 `num_frames`、重叠策略一致；所有 `history_idx` 长度须等于新 `num_history`；去掉或更新写死列表。
- Policy 侧：`rollout_interact_pi.py` 内部状态长度有上限（如 15），`pred_step` 过大可能不够。
- 旧 checkpoint 在更长窗口上可能能前向，但分布与训练不一致，**建议重新训练或至少微调**。

---

## 7.5 焊接数据：与官方跳帧逻辑对齐后的训练链路

为了与预训练 checkpoint 的「随机跳帧 + 历史塌缩」分布尽量对齐，焊接数据走的索引/数据集已经按 `Dataset_mix` 的 skip 规则重构。

### 7.5.1 索引输出格式（anchor v1）

`ctrl_world/scripts/build_welding_online_index.py` 现在输出：

```text
<output-root>/
  sessions/<session_id>.json        # 每条 session 的完整帧序列与逐帧动作
  online_index_train.jsonl          # 每行一个 anchor 记录
  online_index_val.jsonl            # 同上
  stat.json
  summary.json
  logs/
```

anchor 记录示意：

```json
{"__key__": "...", "session_id": "...", "session_path": "sessions/<id>.json", "anchor_idx": 137, "split": "train", "instruction": "welding"}
```

参数变化：

- 删除 `--fps-downsample-ratio`、`--num-action-per-chunk`（序列长度由 `num_history + num_frames` 决定，步长由 dataset 随机化）。
- 拆分 `start_frame_interval` 为 `--train-start-frame-interval`（默认 `1`）与 `--val-start-frame-interval`（默认 `10`）。

### 7.5.2 训练时的跳帧逻辑（dataset 内）

`dataset/dataset_welding_online.py:WeldingOnlineDataset._sample_rgb_ids` 等价复刻官方：

- `skip = random.choice(welding_skip_choices)`（默认 `[1, 2]`）
- `skip_his = skip * welding_skip_his_multiplier`（默认 4）
- `random() < welding_skip_his_zero_prob` 时令 `skip_his = 0`（默认 0.15）
- 历史索引：`[anchor - i*skip_his for i in num_history..1] + [anchor]`
- 未来索引：`[anchor + i*skip for i in 1..num_frames-1]`
- `np.clip(rgb_id, 0, frame_len-1)`

val 模式下若 `welding_deterministic_val_skip=True`（默认），固定 `skip=1, skip_his=welding_skip_his_multiplier`，以保证评估可复现。

### 7.5.3 调参开关

`config.py:wm_args` 新增：

| 字段 | 默认 | 说明 |
|------|------|------|
| `welding_skip_choices` | `[1, 2]` | 未来段随机 skip 候选集合 |
| `welding_skip_his_multiplier` | `4` | `skip_his = skip * 此值` |
| `welding_skip_his_zero_prob` | `0.15` | 历史段塌缩为重复帧的概率 |
| `welding_deterministic_val_skip` | `True` | val 是否走确定性采样 |

`ctrl_world/scripts/train_wm.py` CLI 同步暴露 `--welding_skip_choices "1,2"` / `--welding_skip_his_multiplier 4` / `--welding_skip_his_zero_prob 0.15` / `--welding_deterministic_val_skip true|false`。

### 7.5.4 仍待处理的遗留项（不在本次实现）

| 风险 | 说明 |
|------|------|
| 动作语义不一致 | 预训练 action = `cartesian_pos(6) + gripper(1)`（位姿状态）；焊接当前写的是 `control_speed.csv` 的 6 维速度命令均值 + 1 维 padding。预训练 `action_encoder` 学到的是位姿分布，velocity 直接喂入会偏离训练分布，迁移效果受限。后续需在 session 元数据里补 EE pose / TCP 位姿，或对速度做积分。 |
| stat.json 不可比 | 当前 `state_01 / state_99` 是基于速度分布算的，与预训练归一化区间不一致；只要动作语义不改，归一化层就必须重学。 |
| rollout `num_history*4` 硬编码 | `ctrl_world/scripts/rollout_replay_traj.py` 等里 history buffer 长度按 `num_history*4` 占位、`history_idx` 写死，改 `num_history` 需联动检查。 |
| 旧 11 帧窗口 JSONL 不兼容 | 必须重新跑 `build_welding_online_index.sh` 才能用新 dataset。 |

---

## 8. 代码引用索引（便于跳转）

| 主题 | 文件 |
|------|------|
| 默认 `num_history` / `num_frames` | `config.py` |
| 视频帧与 `action` 构造 | `dataset/dataset_droid_exp33.py` |
| 训练 forward、当前帧条件、loss 切片 | `models/ctrl_world.py` |
| 推理 pipeline、history 与 latents 拼接 | `models/pipeline_ctrl_world.py` |
| 验证视频切分 | `ctrl_world/scripts/train_wm.py`（`validate_video_generation`） |
| Rollout 窗口与 `history_idx` | `ctrl_world/scripts/rollout_interact_pi.py`、`ctrl_world/scripts/rollout_replay_traj.py` 等 |
| 焊接 session 元数据/anchor 索引 | `ctrl_world/scripts/build_welding_online_index.py`、`ctrl_world/scripts/_welding_index_common.py` |
| 焊接训练数据集（跳帧采样） | `dataset/dataset_welding_online.py` |
| 焊接跳帧开关 | `config.py:welding_skip_*`、`ctrl_world/scripts/train_wm.py` CLI |

---

*文档与仓库实现一致；若后续修改默认超参或注释，请以代码为准并更新本节。*
