<div align="center">
<h2><center>👉 Ctrl-World：面向机器人操作的可控生成式世界模型 </h2>

[Yanjiang Guo*](https://robert-gyj.github.io), [Lucy Xiaoyang Shi*](https://lucys0.github.io),  [Jianyu Chen](http://people.iiis.tsinghua.edu.cn/~jychen/), [Chelsea Finn](https://ai.stanford.edu/~cbfinn/)

 \*Equal contribution; Stanford University, Tsinghua University

ICLR 2026

<a href='https://arxiv.org/abs/2510.10125'><img src='https://img.shields.io/badge/ArXiv-2510.10125-red'></a> 
<a href='https://ctrl-world.github.io/'><img src='https://img.shields.io/badge/Project-Page-Blue'></a> 

</div>

**简介：** Ctrl-World 是基于 Stable Video Diffusion 的动作条件世界模型。输入历史观测帧 + 动作序列，生成未来视频片段，支持在世界模型内部闭环执行 VLA 策略，用于评估和改进策略的指令跟随能力。

<p>
    <img src="synthetic_traj/gallery/ctrl_world.jpg" alt="wild-data" width="100%" />
</p>

## 安装

```bash
conda create -n ctrl-world python==3.11
conda activate ctrl-world
pip install -r requirements.txt
```

## 预训练模型

| 模型 | 说明 | 大小 |
|---|---|---|
| [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) | 文本与图像编码器 | ~600M |
| [SVD](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid) | 视频扩散基座模型 | ~8G |
| [Ctrl-World](https://huggingface.co/yjguo/Ctrl-World) | 在 DROID 上训练的世界模型 | ~8G |
| [DROID](https://huggingface.co/datasets/cadene/droid_1.0.1) | 机器人操作数据集 | ~370G |

## 推理

### (1) 重放 DROID 记录轨迹

将记录的真实动作序列喂给世界模型，自回归生成视频，输出 GT 与预测的对比视频。

```bash
CUDA_VISIBLE_DEVICES=0 python -m ctrl_world.scripts.rollout_replay_traj \
  --dataset_root_path dataset_example \
  --dataset_meta_info_path dataset_meta_info \
  --dataset_names droid_subset \
  --svd_model_path ${SVD路径} \
  --clip_model_path ${CLIP路径} \
  --ckpt_path ${Ctrl-World权重路径}
```

### (2) 键盘交互控制

通过键盘指令控制世界模型中的机器人。可用指令：`{ l左 r右 f前 b后 u上 d下 o开夹爪 c关夹爪 }`。

```bash
CUDA_VISIBLE_DEVICES=0 python -m ctrl_world.scripts.rollout_key_board \
  --dataset_root_path dataset_example \
  --dataset_meta_info_path dataset_meta_info \
  --dataset_names droid_subset \
  --svd_model_path ${SVD路径} --clip_model_path ${CLIP路径} \
  --ckpt_path ${Ctrl-World权重路径} \
  --task_type keyboard --keyboard lllrrr
```

### (3) 与 π₀.₅ 策略交互

策略闭环 rollout：π₀.₅ 输出动作 → 世界模型生成下一帧 → 策略再观察 → 循环。

```bash
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 python -m ctrl_world.scripts.rollout_interact_pi \
  --dataset_root_path dataset_example \
  --dataset_meta_info_path dataset_meta_info \
  --dataset_names droid_subset \
  --svd_model_path ${SVD路径} --clip_model_path ${CLIP路径} \
  --ckpt_path ${Ctrl-World权重路径} --pi_ckpt ${π₀.₅权重路径} \
  --task_type pickplace
```

### (4) 评估后训练权重（LIBERO）

指定验证轨迹和起始帧，重放动作并生成对比视频。

```bash
CUDA_VISIBLE_DEVICES=4 python -m ctrl_world.scripts.rollout_replay_traj \
  --ckpt_path ${后训练权重路径} \
  --svd_model_path ${SVD路径} --clip_model_path ${CLIP路径} \
  --dataset_root_path ${dataset_example路径} \
  --dataset_names libero_spatial2 \
  --dataset_meta_info_path ${meta_info路径} \
  --dataset_cfgs libero_spatial2 \
  --val_ids 45,95,145 \
  --val_start_idxs 10,20,30
```

## 训练

### (1) 准备 DROID 数据集

```bash
# 提取 VAE latent
accelerate launch dataset_example/extract_latent.py \
  --droid_hf_path ${DROID路径} --droid_output_path dataset_example/droid --svd_path ${SVD路径}

# 生成元信息（归一化统计量、采样列表）
python dataset_meta_info/create_meta_info.py \
  --droid_output_path dataset_example/droid --dataset_name droid
```

### (2) 在 DROID 上训练

```bash
# 小批量子集测试
CUDA_VISIBLE_DEVICES=0,1,2,3 WANDB_MODE=offline accelerate launch --main_process_port 29501 \
  --module ctrl_world.scripts.train_wm \
  --dataset_root_path dataset_example --dataset_meta_info_path dataset_meta_info \
  --dataset_names droid_subset \
  --svd_model_path ${SVD路径} --clip_model_path ${CLIP路径} \
  --ckpt_path ${Ctrl-World权重路径}

# 全量数据训练
accelerate launch --main_process_port 29501 --module ctrl_world.scripts.train_wm \
  --dataset_root_path dataset_example --dataset_meta_info_path dataset_meta_info \
  --dataset_names droid \
  --svd_model_path ${SVD路径} --clip_model_path ${CLIP路径}
```

### (3) 转换 LIBERO 数据格式

将 LIBERO HDF5 转为 Ctrl-World 格式（VAE latent + 标注 + 归一化统计量）。

```bash
CUDA_VISIBLE_DEVICES=7 python -m ctrl_world.scripts.convert_libero_spatial_to_ctrlworld \
  --src-root ${LIBERO_HDF5路径} \
  --dataset-root ${dataset_example}/libero \
  --meta-root ${meta_info路径} \
  --dataset-name object \
  --svd-model-path ${SVD路径} \
  --height 192 --width 320 \
  --val-ratio 0.1
```
eg. 
```bash
CUDA_VISIBLE_DEVICES=7 python -m ctrl_world.scripts.convert_libero_spatial_to_ctrlworld \
  --src-root /mnt/data/lcx3/dataset/libero_object/ \
  --dataset-root /mnt/data/lcx3/dataset/dataset_example_libero/ \
  --meta-root /mnt/data/lcx3/dataset/dateset_meta_info/ \
  --dataset-name object \
  --svd-model-path /mnt/data/lcx3/checkpoint/ctrl_world/svd/svd_model/ \
  --height 192 --width 320 \
  --val-ratio 0.1
```
### (4) 在 LIBERO 上后训练（两阶段）

**阶段一**：适配 LIBERO 机体与环境

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 WANDB_MODE=offline accelerate launch --main_process_port 29500 \
  --module ctrl_world.scripts.train_wm \
  --dataset_root_path /mnt/data/lcx3/dataset/dataset_example_libero --dataset_meta_info_path /mnt/data/lcx3/dataset/dateset_meta_info \
  --dataset_names spatial --dataset_cfgs spatial \
  --num_cams 2 --down_sample 1 \
  --svd_model_path /mnt/data/lcx3/checkpoint/ctrl_world/svd/svd_model/ --clip_model_path /mnt/data/lcx3/checkpoint/ctrl_world/clip/clip_model \
  --ckpt_path /mnt/data/lcx3/checkpoint/ctrl_world/pretrain_model/pretrained_model_wm.pt \
  --train_batch_size 1 --gradient_accumulation_steps 4 \
  --tag libero2
```

**阶段二**：针对特定任务微调

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 WANDB_MODE=offline accelerate launch --main_process_port 0 \
  --module ctrl_world.scripts.train_wm \
  --dataset_root_path dataset_example/libero --dataset_meta_info_path dataset_meta_info \
  --dataset_names object --dataset_cfgs object \
  --num_cams 2 --down_sample 1 \
  --svd_model_path /mnt/data/lcx3/checkpoint/ctrl_world/svd/svd_model --clip_model_path /mnt/data/lcx3/checkpoint/ctrl_world/clip/clip_model \
  --ckpt_path /mnt/data/lcx3/checkpoint/ctrl_world/pretrain_model/pretrained_model_wm.pt \
  --train_batch_size 4 --gradient_accumulation_steps 1 \
  --tag libero_object \
  --checkpointing_steps 20000 --max_train_steps 100000 --validation_steps 1000
```

<p>
    <img src="synthetic_traj/gallery/post-trained_1.gif" alt="wild-data" width="40%" />
    <img src="synthetic_traj/gallery/post-trained_2.gif" alt="wild-data" width="40%" />
</p>

## 致谢

基于 [Stable-Video-Diffusion](https://github.com/Stability-AI/generative-models) 和 [openpi](https://github.com/Physical-Intelligence/openpi) 开发。

## 引用

```
@article{guo2025ctrl,
  title={Ctrl-world: A controllable generative world model for robot manipulation},
  author={Guo, Yanjiang and Shi, Lucy Xiaoyang and Chen, Jianyu and Finn, Chelsea},
  journal={arXiv preprint arXiv:2510.10125},
  year={2025}
}
```
