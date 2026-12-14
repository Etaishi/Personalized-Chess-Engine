"""Per-player ALLIE fine-tuning with LoRA.

The base GPT-2 backbone is frozen; LoRA adapters are attached to the attention
and MLP projection layers, while the value_head, time_head and control_embeds
stay full precision and trainable. The saved checkpoint holds only those
trainable parameters plus the LoRA config needed to rebuild the model.

Typical run:
    python -m src.finetune --player PLAYER \\
        --train_file data/PLAYER_train.jsonl \\
        --val_file   data/PLAYER_val.jsonl \\
        --test_file  data/PLAYER_test.jsonl \\
        --output_dir models/lora --epochs 3
"""

import argparse
import logging
import random
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

from . import paths
from .core import (
    DEVICE,
    PHASES,
    SKIP_PLY,
    _apply_lora,
    _get_inner_gpt2,
    _try_reverse_bettertransformer,
    add_file_handler,
    apply_player_mask,
    compute_lora_norms,
    evaluate_full,
    get_lr,
    load_records,
    precompute_eval_cache,
    seed_all,
)
from .train_log import StatsLogger, env_snapshot, sha256_file

from modeling.data import UCITokenizer, json_to_game
from modeling.model import initialize_model
from modeling.utils import to_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--player", required=True)
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--val_file", required=True)
    parser.add_argument(
        "--test_file", default=None,
        help="Test JSONL. If omitted, derived from val_file (_val -> _test).",
    )
    parser.add_argument(
        "--test_eval_games", type=int, default=None,
        help="Number of games used in the test eval (None = all).",
    )
    parser.add_argument(
        "--skip_test_eval", action="store_true",
        help="Skip the pre/post-training test-set evals.",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--max_iters", type=int, default=None,
        help="Total iters. If unset, computed from --epochs.",
    )
    parser.add_argument(
        "--epochs", type=int, default=1,
        help="Number of epochs (each game is seen exactly once). Default 1.",
    )
    parser.add_argument(
        "--shuffle_seed", type=int, default=42,
        help="Seed for train ordering (deterministic).",
    )
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min_lr", type=float, default=2e-5)
    parser.add_argument("--warmup_iters", type=int, default=100)
    parser.add_argument("--eval_interval", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument(
        "--val_games", type=int, default=200,
        help="Per-eval val sample (200 games ~ 5K positions, a reasonable noise/speed trade-off).",
    )
    parser.add_argument("--base_config", default=paths.BASE_CONFIG)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--base_checkpoint", default=paths.BASE_CHECKPOINT
    )
    parser.add_argument(
        "--log_interval", type=int, default=10,
        help="Log loss/lr/grad_norm/mem stats every N iters (default 10).",
    )
    parser.add_argument(
        "--use_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use precompute_eval_cache for evaluate_full. Default True "
             "(eval ~2-3x faster with the same metric). Use --no-use-cache to "
             "compute legal moves on the fly (json_to_partial_game at every halfmove).",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable gradient checkpointing on the GPT-2 backbone. Cuts activation "
             "memory ~3-5x at the cost of slower iterations.",
    )
    parser.add_argument(
        "--lora_target_modules",
        default="c_attn,c_proj,c_fc",
        help="Comma-separated LoRA target module names. Default: all attn+mlp.",
    )
    parser.add_argument(
        "--early_stop_patience", type=int, default=0,
        help="Early-stop patience in number of evals. 0 = disabled (default). "
             "If this many evals have passed since best_val_acc, training stops early; "
             "the final test eval and completed event are still written normally.",
    )
    parser.add_argument(
        "--player_loss_only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Training loss only on the player's own moves (default True). "
             "Use --no-player_loss_only to train on full-game loss.",
    )
    args = parser.parse_args()
    target_modules = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]

    output_dir = paths.lora_dir(args.player, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_path = paths.lora_ckpt(args.player, "best", args.output_dir)
    last_path = paths.lora_ckpt(args.player, "last", args.output_dir)
    resume_path = paths.lora_ckpt(args.player, "resume", args.output_dir)
    log_path = paths.lora_log(args.player, args.output_dir)
    stats_path = paths.lora_stats(args.player, args.output_dir)
    add_file_handler(log_path)
    stats = StatsLogger(stats_path)
    logger.info(f"Output dir: {output_dir}")
    logger.info(f"Stats: {stats_path}")

    seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True

    config = OmegaConf.load(args.base_config)
    tokenizer = UCITokenizer(**config.data_config.tokenizer_config)

    # Prepare ctx and val_records early - they are needed for the FP baseline eval.
    # On CUDA this is bf16 autocast; on CPU it is a no-op (fp32), so the pipeline
    # can run without a GPU.
    ctx = torch.amp.autocast(
        device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()
    )
    val_records = load_records(args.val_file)

    n_val_each_eval = (
        min(args.val_games, len(val_records))
        if args.val_games is not None
        else len(val_records)
    )
    logger.info(
        f"Val set: {len(val_records)} games. Per-eval sample: {n_val_each_eval}"
    )

    # Test split (for the final test number). Derived from val_file.
    if args.test_file:
        test_file = Path(args.test_file)
    else:
        vp = Path(args.val_file)
        if vp.name.endswith("_val.jsonl"):
            test_file = vp.with_name(vp.name.replace("_val.jsonl", "_test.jsonl"))
        else:
            test_file = None
    test_records: list[dict] = []
    if test_file and test_file.exists():
        test_records = load_records(test_file)
        logger.info(f"Test set: {test_file.name} ({len(test_records)} games)")
    else:
        logger.warning(
            f"Test JSONL not found ({test_file}). Skipping the test-set eval."
        )

    # Eval cache (when use_cache=True). Model-independent; built once at run start.
    val_cache = None
    test_cache = None
    if args.use_cache:
        t_cb = time.time()
        val_cache = precompute_eval_cache(val_records[:n_val_each_eval], tokenizer)
        if test_records:
            test_cache = precompute_eval_cache(test_records, tokenizer)
        logger.info(
            f"Eval cache build: {time.time()-t_cb:.2f}s "
            f"(val={len(val_cache)} games, test={len(test_cache) if test_cache else 0})"
        )

    # Detect resume state early - to skip the FP baseline
    is_resumed = resume_path.exists()

    logger.info("Loading model (fp32)...")
    model = initialize_model(tokenizer, **config.model_config)
    ckpt = torch.load(args.base_checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model"])

    # FP TEST baseline - original ALLIE on the test split. Reference value for the
    # fine-tuning comparison. Done only on the first run; skipped on resume.
    if (
        not is_resumed
        and not args.skip_test_eval
        and test_records
    ):
        n_test = args.test_eval_games or len(test_records)
        n_test = min(n_test, len(test_records))
        model = model.to(DEVICE)
        logger.info(f"FP TEST baseline (n={n_test}, original ALLIE)...")
        t_ft0 = time.time()
        fp_test_metrics = evaluate_full(
            model, tokenizer, test_records, ctx, n=n_test, cache=test_cache
        )
        t_ft1 = time.time()
        logger.info(
            f"FP test baseline: top1={fp_test_metrics['top1']*100:.2f}% "
            f"top3={fp_test_metrics['top3']*100:.2f}% mtp={fp_test_metrics['mean_true_prob']:.3f} "
            f"n_pos={fp_test_metrics['n_positions']} ({t_ft1-t_ft0:.1f}s)"
        )
        stats.log(
            "baseline_eval_fp_test",
            split="test",
            n_games=n_test,
            wallclock_s=round(t_ft1 - t_ft0, 2),
            precision="bf16_autocast",
            **fp_test_metrics,
        )
        model = model.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info("Reversing BetterTransformer (peft compatibility)...")
    model = _try_reverse_bettertransformer(model)

    logger.info("Backbone stays fp32 with bf16 autocast (classic mixed precision).")

    logger.info(
        f"Attaching LoRA adapters (r={args.lora_r}, alpha={args.lora_alpha}, "
        f"targets={target_modules})..."
    )
    model = _apply_lora(
        model,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        target_modules=target_modules,
    )

    if args.gradient_checkpointing:
        gpt2_inner = _get_inner_gpt2(model)
        if hasattr(gpt2_inner, "gradient_checkpointing_enable"):
            gpt2_inner.gradient_checkpointing_enable()
            # use_cache=False is required, otherwise HF warns
            if hasattr(gpt2_inner, "config"):
                gpt2_inner.config.use_cache = False
            logger.info("Gradient checkpointing enabled (use_cache=False).")
        else:
            logger.warning(
                "gradient_checkpointing requested but the inner GPT-2 lacks the method."
            )

    # Freeze the backbone; only LoRA + the heads are trained
    for name, param in model.named_parameters():
        if "lora_" not in name:
            param.requires_grad = False

    # Make the heads (value_head, time_head, control_embeds) trainable
    extra_trainable_names = ("value_head", "time_head", "control_embeds")
    for name, param in model.named_parameters():
        if any(tag in name for tag in extra_trainable_names):
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Trainable params: {trainable:,} / {total:,} ({trainable/total*100:.3f}%)"
    )

    model = model.to(DEVICE)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.0,
        fused=torch.cuda.is_available(),  # fused kernels are CUDA-only
    )

    train_records = load_records(args.train_file)

    # Derive the iter count from epochs (if max_iters was not given explicitly).
    iters_per_epoch = max(1, len(train_records) // args.batch_size)  # drop_last
    if args.max_iters is None:
        args.max_iters = args.epochs * iters_per_epoch
        logger.info(
            f"max_iters derived: {args.epochs} epochs x {iters_per_epoch} iter/epoch = {args.max_iters}"
        )
    else:
        approx_epochs = args.max_iters / iters_per_epoch
        logger.info(
            f"max_iters explicit: {args.max_iters} (~{approx_epochs:.2f} epochs)"
        )
    if args.warmup_iters >= args.max_iters:
        logger.warning(
            f"warmup_iters ({args.warmup_iters}) >= max_iters ({args.max_iters}): the run "
            f"ends inside the LR ramp, so there is no cosine decay phase."
        )

    white_count = sum(1 for r in train_records if r.get("player-color") == "white")
    black_count = sum(1 for r in train_records if r.get("player-color") == "black")
    logger.info(
        f"Train: {len(train_records)} games (white: {white_count}, black: {black_count})"
    )
    loss_scope = "player moves only" if args.player_loss_only else "all moves"
    logger.info(f"Val eval: player moves only | Loss: {loss_scope}")
    logger.info(f"Training: {args.max_iters} iters, lr={args.lr}")

    stats.log(
        "run_start",
        player=args.player,
        hparams={
            "max_iters": args.max_iters,
            "epochs": args.epochs,
            "iters_per_epoch": iters_per_epoch,
            "effective_epochs": args.max_iters / iters_per_epoch,
            "shuffle_seed": args.shuffle_seed,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "warmup_iters": args.warmup_iters,
            "eval_interval": args.eval_interval,
            "batch_size": args.batch_size,
            "val_games": args.val_games,
            "val_games_effective": n_val_each_eval,
            "log_interval": args.log_interval,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "lora_target_modules": target_modules,
            "gradient_checkpointing": args.gradient_checkpointing,
            "base_checkpoint": args.base_checkpoint,
            "use_cache": args.use_cache,
            "early_stop_patience": args.early_stop_patience,
            "player_loss_only": args.player_loss_only,
            "player_loss_skip_ply": SKIP_PLY,
        },
        data={
            "train_games": len(train_records),
            "val_games_total": len(val_records),
            "white_count": white_count,
            "black_count": black_count,
        },
        model={
            "trainable_params": trainable,
            "total_params": total,
            "trainable_pct": trainable / total * 100,
        },
        # Provenance: pin which data and which base checkpoint produced this run, so a
        # result can be traced back to the exact code and inputs.
        provenance={
            "train_file": args.train_file,
            "train_sha256": sha256_file(args.train_file),
            "val_file": args.val_file,
            "val_sha256": sha256_file(args.val_file),
            "test_file": test_file.as_posix() if test_file else None,
            "test_sha256": sha256_file(test_file),
            "base_checkpoint": args.base_checkpoint,
            "base_checkpoint_sha256": sha256_file(args.base_checkpoint),
        },
        env=env_snapshot(),
    )

    best_accuracy = 0.0
    best_iter = 0
    start_iter = 0
    run_start_wallclock = time.time()
    model.train()
    t0 = time.time()

    # Deterministic epoch-based sampling: every game is seen exactly once (no with-replacement).
    # A permutation per epoch is generated from shuffle_seed + epoch_num.
    permutation_cache = {"epoch": -1, "perm": None}

    def get_batch_indices(iter_num: int) -> list[int]:
        epoch_num = iter_num // iters_per_epoch
        pos_in_epoch = iter_num % iters_per_epoch
        if permutation_cache["epoch"] != epoch_num:
            rng = random.Random(args.shuffle_seed + epoch_num)
            perm = list(range(len(train_records)))
            rng.shuffle(perm)
            permutation_cache["epoch"] = epoch_num
            permutation_cache["perm"] = perm
        perm = permutation_cache["perm"]
        start = pos_in_epoch * args.batch_size
        end = start + args.batch_size
        return perm[start:end]

    def _trainable_state():
        return {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if any(
                tag in k
                for tag in ("lora_", "value_head", "time_head", "control_embeds")
            )
        }

    def _save(path, iter_num, acc):
        # Save only the trainable (LoRA + head) parameters
        torch.save(
            {
                "iter_num": iter_num,
                "best_val_acc": acc,
                "trainable_state": _trainable_state(),
                "lora_config": {
                    "r": args.lora_r,
                    "alpha": args.lora_alpha,
                    "dropout": args.lora_dropout,
                    "target_modules": list(target_modules),
                },
                "base_checkpoint": args.base_checkpoint,
            },
            path,
        )

    def _save_resume(next_iter):
        # Atomic write: tmp -> rename, prevents partial writes
        tmp = resume_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "next_iter": next_iter,
                "best_accuracy": best_accuracy,
                "best_iter": best_iter,
                "trainable_state": _trainable_state(),
                "optimizer": optimizer.state_dict(),
                "python_random": random.getstate(),
                "torch_random": torch.get_rng_state(),
                "torch_cuda_random": (
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                ),
                "args": vars(args),
            },
            tmp,
        )
        tmp.replace(resume_path)

    if is_resumed:
        logger.info(f"Resume snapshot found: {resume_path}")
        snap = torch.load(resume_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(
            {k: v.to(DEVICE) for k, v in snap["trainable_state"].items()},
            strict=False,
        )
        logger.info(
            f"  trainable loaded (missing={len(missing)}, unexpected={len(unexpected)})"
        )
        optimizer.load_state_dict(snap["optimizer"])
        # Move the AdamW state tensors to the device
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(DEVICE)
        start_iter = snap["next_iter"]
        best_accuracy = snap["best_accuracy"]
        best_iter = snap["best_iter"]
        random.setstate(snap["python_random"])
        torch.set_rng_state(snap["torch_random"])
        if snap.get("torch_cuda_random") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(snap["torch_cuda_random"])
        logger.info(
            f"  iter={start_iter}, best_acc={best_accuracy*100:.2f}% (iter {best_iter})"
        )
        stats.log("resumed_from", from_iter=start_iter, best_accuracy=best_accuracy, best_iter=best_iter)
        if start_iter > args.max_iters:
            logger.info("Resume snapshot already passed max_iters; treating training as done.")

    # The iter-0 eval measures the base (LoRA=0) state. The FP test baseline and the
    # final test eval provide the test-set numbers.
    last_completed_iter = start_iter - 1
    iter_loss_sum = 0.0
    iter_loss_count = 0
    try:
        for iter_num in range(start_iter, args.max_iters + 1):
            iter_t0 = time.time()
            lr = get_lr(
                iter_num, args.warmup_iters, args.max_iters, args.lr, args.min_lr
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Periodic eval + a guaranteed eval on the final iter (so that when max_iters is
            # not a multiple of eval_interval the last block still gets evaluated: e.g.
            # max_iters=1998, eval_interval=500 -> evals at 0/500/1000/1500 but not 1998).
            if iter_num % args.eval_interval == 0 or iter_num == args.max_iters:
                t_e0 = time.time()
                metrics = evaluate_full(
                    model, tokenizer, val_records, ctx, n=n_val_each_eval, cache=val_cache
                )
                t_e1 = time.time()
                acc = metrics["top1"]
                logger.info(
                    f"iter {iter_num}: top1={acc*100:.2f}% top3={metrics['top3']*100:.2f}% "
                    f"mtp={metrics['mean_true_prob']:.3f} val_loss={metrics['val_loss']:.4f} "
                    f"lr={lr:.2e} eval_t={t_e1-t_e0:.1f}s window_t={t_e0-t0:.1f}s"
                )
                stats.log(
                    "eval",
                    iter=iter_num,
                    lr=lr,
                    wallclock_s=round(t_e1 - t_e0, 2),
                    window_train_s=round(t_e0 - t0, 2),
                    best_so_far=best_accuracy,
                    **metrics,
                )
                t0 = time.time()

                if acc > best_accuracy:
                    delta = acc - best_accuracy
                    best_accuracy = acc
                    best_iter = iter_num
                    _save(best_path, iter_num, acc)
                    logger.info(f"  -> New best: {acc*100:.2f}% (iter {iter_num})")
                    stats.log(
                        "best_update",
                        iter=iter_num,
                        val_acc=acc,
                        delta=delta,
                    )

                _save_resume(iter_num + 1)

                # Early stop: stop once `patience` evals have passed since best_iter.
                # best_iter==0 special case: if the iter-0 eval is the best, it still counts.
                if args.early_stop_patience > 0 and iter_num > 0:
                    evals_since_best = (iter_num - best_iter) // args.eval_interval
                    if evals_since_best > args.early_stop_patience:
                        logger.info(
                            f"Early stop: best @ iter {best_iter} "
                            f"({best_accuracy*100:.2f}%), patience "
                            f"{args.early_stop_patience} evals exceeded."
                        )
                        stats.log(
                            "early_stopped",
                            at_iter=iter_num,
                            best_iter=best_iter,
                            best_val_acc=best_accuracy,
                            evals_since_best=evals_since_best,
                            patience=args.early_stop_patience,
                        )
                        last_completed_iter = iter_num
                        break

            if iter_num >= args.max_iters:
                last_completed_iter = iter_num
                break

            indices = get_batch_indices(iter_num)
            games = []
            batch_records = []
            for idx in indices:
                try:
                    games.append(json_to_game(train_records[idx]))
                    batch_records.append(train_records[idx])
                except Exception:
                    continue

            if not games:
                last_completed_iter = iter_num
                continue

            # N games in a single forward+backward, padding masked with -100
            try:
                batch = tokenizer.pad_and_collate(games)
                if args.player_loss_only:
                    # Loss only on the player's own moves.
                    mask_kept, mask_total = apply_player_mask(
                        batch["labels"], batch_records, skip_ply=SKIP_PLY
                    )
                else:
                    mask_kept = mask_total = None
                batch = to_device(batch, DEVICE)
                with ctx:
                    outputs = model(**batch)
                loss = outputs["loss"]
                loss.backward()
                batch_loss_value = loss.item()
                valid_count = len(games)
            except Exception:
                last_completed_iter = iter_num
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            last_completed_iter = iter_num

            iter_loss_sum += batch_loss_value
            iter_loss_count += 1

            if args.log_interval and iter_num % args.log_interval == 0:
                avg_loss = iter_loss_sum / max(iter_loss_count, 1)
                iter_dt = time.time() - iter_t0
                mem_gb = (
                    torch.cuda.memory_allocated() / 1e9
                    if torch.cuda.is_available() else 0.0
                )
                lora_norms = compute_lora_norms(model)
                mask_ratio = (
                    (mask_kept / mask_total)
                    if (mask_total is not None and mask_total > 0) else None
                )
                stats.log(
                    "iter",
                    iter=iter_num,
                    loss=batch_loss_value,
                    loss_avg_window=avg_loss,
                    lr=lr,
                    grad_norm=float(grad_norm),
                    valid_count=valid_count,
                    iter_time_s=round(iter_dt, 3),
                    gpu_mem_gb=round(mem_gb, 3),
                    mask_kept=mask_kept,
                    mask_total=mask_total,
                    mask_kept_ratio=mask_ratio,
                    **lora_norms,
                )
                iter_loss_sum = 0.0
                iter_loss_count = 0
    except KeyboardInterrupt:
        logger.info(
            f"Training interrupted (Ctrl+C). Saving resume snapshot (iter {last_completed_iter+1})..."
        )
        _save_resume(last_completed_iter + 1)
        logger.info(f"Resume snapshot: {resume_path}")
        logger.info("Restarting will continue from where it left off.")
        stats.log(
            "interrupted",
            next_iter=last_completed_iter + 1,
            best_val_acc=best_accuracy,
            best_iter=best_iter,
            total_time_s=round(time.time() - run_start_wallclock, 2),
        )
        stats.close()
        return

    logger.info(
        f"Done. Best iter: {best_iter}, val_acc: {best_accuracy*100:.2f}%"
    )

    _save(last_path, args.max_iters, best_accuracy)

    import shutil

    if not best_path.exists():
        shutil.copy(last_path, best_path)

    # Training complete -> keep the resume snapshot (for extending).
    # Rerunning with a larger --max_iters will continue from where it left off.
    # To start clean, delete it manually: rm models/lora/<player>/<player>_lora_resume.pt
    if resume_path.exists():
        logger.info(
            f"Resume snapshot kept: {resume_path}\n"
            f"  -> Rerunning with a larger --max_iters will continue from where it left off."
        )

    # Final test eval - load best.pt and measure on the test split.
    final_test_metrics = None
    if test_records and not args.skip_test_eval and best_path.exists():
        n_test = args.test_eval_games or len(test_records)
        n_test = min(n_test, len(test_records))
        logger.info("Loading best.pt (for the final test eval)...")
        best_ckpt = torch.load(best_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(
            {k: v.to(DEVICE) for k, v in best_ckpt["trainable_state"].items()},
            strict=False,
        )
        logger.info(
            f"  best loaded (missing={len(missing)}, unexpected={len(unexpected)})"
        )
        logger.info(
            f"Final test eval (n={n_test}, LoRA, best iter={best_iter})..."
        )
        t_ft0 = time.time()
        final_test_metrics = evaluate_full(
            model, tokenizer, test_records, ctx, n=n_test, cache=test_cache
        )
        t_ft1 = time.time()
        logger.info(
            f"Final test: top1={final_test_metrics['top1']*100:.2f}% "
            f"top3={final_test_metrics['top3']*100:.2f}% "
            f"top5={final_test_metrics['top5']*100:.2f}% "
            f"mtp={final_test_metrics['mean_true_prob']:.3f} "
            f"n_pos={final_test_metrics['n_positions']} ({t_ft1-t_ft0:.1f}s)"
        )
        logger.info(f"  {'phase':<12}{'top1':>8}{'top3':>8}{'top5':>8}{'n':>8}")
        for phase in PHASES:
            n_phase = final_test_metrics["phase_n_positions"][phase]
            if not n_phase:
                continue
            logger.info(
                f"  {phase:<12}"
                f"{final_test_metrics['phase_top1'][phase]*100:7.2f}%"
                f"{final_test_metrics['phase_top3'][phase]*100:7.2f}%"
                f"{final_test_metrics['phase_top5'][phase]*100:7.2f}%"
                f"{n_phase:8d}"
            )
        stats.log(
            "final_test_eval",
            split="test",
            n_games=n_test,
            wallclock_s=round(t_ft1 - t_ft0, 2),
            best_iter=best_iter,
            **final_test_metrics,
        )

    stats.log(
        "completed",
        max_iters=args.max_iters,
        best_val_acc=best_accuracy,
        best_iter=best_iter,
        final_test_top1=final_test_metrics["top1"] if final_test_metrics else None,
        total_time_s=round(time.time() - run_start_wallclock, 2),
    )
    stats.close()


if __name__ == "__main__":
    main()
