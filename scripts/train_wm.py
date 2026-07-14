#!/usr/bin/env python3
from runpy import run_module


if __name__ == "__main__":

    # reset parameters with command line
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--svd_model_path', type=str, default=None)
    parser.add_argument('--clip_model_path', type=str, default=None)
    parser.add_argument('--ckpt_path', type=str, default=None)
    parser.add_argument('--dataset_root_path', type=str, default=None)
    parser.add_argument('--dataset_meta_info_path', type=str, default=None)
    parser.add_argument('--dataset_type', type=str, choices=["latent", "welding_online"], default=None)
    parser.add_argument('--train_index_jsonl', type=str, default=None)
    parser.add_argument('--val_index_jsonl', type=str, default=None)
    parser.add_argument('--data_stat_path', type=str, default=None)
    # dataset_names
    parser.add_argument('--dataset_names', type=str, default=None)
    parser.add_argument('--dataset_cfgs', type=str, default=None)
    parser.add_argument('--num_cams', type=int, default=None)
    parser.add_argument('--num_history', type=int, default=None)
    parser.add_argument('--num_frames', type=int, default=None)
    parser.add_argument('--action_dim', type=int, default=None)
    parser.add_argument('--fps', type=int, default=None,
                        help='Video FPS conditioning value; use the converted dataset summary as guidance.')
    parser.add_argument('--num_workers', type=int, default=None)
    parser.add_argument('--max_bad_sample_retries', type=int, default=None)
    parser.add_argument('--vae_encode_batch_size', type=int, default=None)
    parser.add_argument('--down_sample', type=int, default=None)
    parser.add_argument('--train_batch_size', type=int, default=None)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=None)
    parser.add_argument('--tag', type=str, default=None)
    parser.add_argument('--exp_name', type=str, default=None)
    parser.add_argument('--validation_loss_batches', type=int, default=None)
    parser.add_argument('--checkpointing_steps', type=int, default=None)
    parser.add_argument('--max_train_steps', type=int, default=None)
    parser.add_argument('--validation_steps', type=int, default=None)
    parser.add_argument('--save_best_val_checkpoint', action='store_true')
    parser.add_argument('--height', type=int, default=None,
                        help='Per-camera image height in pixels (must match dataset video_size[0]).')
    parser.add_argument('--width', type=int, default=None,
                        help='Image width in pixels (must match dataset video_size[1]).')
    parser.add_argument(
        '--label_video_rows',
        type=int,
        default=1,
        help='是否在 samples 视频中标注上下两行语义：1=标注，0=不标注',
    )
    parser.add_argument('--log_backend', type=str, choices=["tensorboard", "wandb", "both", "none"], default=None)
    parser.add_argument(
        '--eval_metrics',
        type=str,
        default=None,
        help='Comma-separated metrics for validation generation: ssim,lpips,psnr,fid. Use "none" to disable.',
    )
    parser.add_argument(
        '--fid_max_frames',
        type=int,
        default=None,
        help='Max number of validation frames per eval call used for FID computation.',
    )
    # welding online dataset skip-frame controls (mirror Dataset_mix defaults)
    parser.add_argument('--welding_skip_choices', type=str, default=None,
                        help='Comma-separated list of skip values for future frames, e.g. "1,2".')
    parser.add_argument('--welding_skip_his_multiplier', type=int, default=None,
                        help='History stride = skip * this multiplier (default 4).')
    parser.add_argument('--welding_skip_his_zero_prob', type=float, default=None,
                        help='Probability of collapsing skip_his to 0 (default 0.15).')
    parser.add_argument('--welding_deterministic_val_skip', type=str, default=None,
                        choices=['true', 'false', '1', '0'],
                        help='If true, val mode uses skip=1, skip_his=skip_his_multiplier for reproducible eval.')
    args_new = parser.parse_args()
    args = wm_args()

    def _coerce_welding_args(new_args):
        if new_args.welding_skip_choices is not None:
            parts = [int(x) for x in str(new_args.welding_skip_choices).split(',') if x.strip()]
            new_args.welding_skip_choices = parts or None
        if new_args.welding_deterministic_val_skip is not None:
            new_args.welding_deterministic_val_skip = (
                str(new_args.welding_deterministic_val_skip).lower() in {'true', '1'}
            )
        return new_args

    args_new = _coerce_welding_args(args_new)

    def merge_args(args, new_args):
        for k, v in new_args.__dict__.items():
            if v is not None:
                args.__dict__[k] = v
        return args
    
    args = merge_args(args, args_new)
    if isinstance(args.ckpt_path, str) and args.ckpt_path.lower() in {"", "none", "null"}:
        args.ckpt_path = None

    if not getattr(args, "exp_name", None):
        now = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        args.exp_name = f"{now}_{args.tag}"
    args.output_dir = os.path.join("model_ckpt", args.tag, args.exp_name)
    args.wandb_run_name = args.exp_name

    main(args)

    # CUDA_VISIBLE_DEVICES=0,1 WANDB_MODE=offline accelerate launch --main_process_port 29501 train_wm.py --dataset_root_path dataset_example --dataset_meta_info_path dataset_meta_info
    # CUDA_VISIBLE_DEVICES=0 accelerate launch --main_process_port 29506 unit_test2.py

    # args = Args()
    # from video_dataset.dataset_droid_exp33 import Dataset_mix
    # dataset = Dataset_mix(args,mode='val')
    # from torch.utils.data import DataLoader
    # dataloader = DataLoader(dataset, batch_size=3, shuffle=True, num_workers=2)
    # model = CrtlWorld(args).to('cuda')
    # # print model parameter num
    # num_params = sum(p.numel() for p in model.parameters())
    # print(f"Number of parameters in the model: {num_params/1000000:.2f}M")
    # optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-6)
    # total_elements = sum(p.numel() for group in optimizer.param_groups for p in group['params'])
    # print(f"Total number of learnable parameters: {total_elements}")
    # model.train()
    

    # for batch in dataloader:
    #     print(batch['latent'].shape)
    #     print(batch['text'])
    #     print(batch['action'].shape)

    #     loss,_ = model(batch)
    #     loss.backward()
    #     optimizer.step()
    #     optimizer.zero_grad()
    #     print(loss.item())





    # device = 'cuda'
    # video_encoder = VideoEncoder(hidden_size=1024).to(device)
    # # count the parameters of the model
    # num_params = sum(p.numel() for p in video_encoder.parameters())
    # print(f"Number of parameters in the model: {num_params/1000000:.2f}M")
    # vae_latent = torch.randn(8, 1, 4, 32, 32).to(device)
    # clip_latent = torch.randn(8, 20, 512).to(device)
    # current_img = video_encoder(vae_latent, clip_latent)
    # print(current_img.shape)  # (8, 1, 4, 32, 32)


    # pos_emb = get_2d_sincos_pos_embed(1024, 16)
    # print(pos_emb.shape)  # (256, 1024)
    # clip_emb = get_1d_sincos_pos_embed_from_grid(1024, np.arange(20))
    # print(clip_emb.shape)  # (20, 512)
