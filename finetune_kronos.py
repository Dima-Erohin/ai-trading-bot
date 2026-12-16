"""
Симметричное дообучение Kronos-small (24.7M) и Kronos-base (102.3M) на Forex + Металлах + Индексах
с жестким временным разделением Train / Val / Out-of-Sample Test (ZERO DATA LEAKAGE).

Ключевые особенности:
1. Токенизатор Kronos-Tokenizer-base заморожен — сохраняется совместимость словаря s1/s2.
2. Симметричная аугментация (50% обычных + 50% зеркально-инвертированных окон [-O, -L, -H, -C]):
   математически устраняет бычий перекос базовых весов Kronos (2.65x LONG bias).
3. Строгое разделение по датам:
   - TRAIN:    timestamps < val_start  (по умолчанию 2025-12 .. 2026-08)
   - VAL:      val_start <= ts < oos_start (2026-09 — для early stopping и выбора лучшего чекпоинта)
   - OOS TEST: ts >= oos_start (2026-10 .. 2026-12 — 100% нетронутый запас для честного бэктеста!)
4. Пре-токенизация на GPU (1-2 мин) + обучение в bf16 с AdamW, Cosine LR, gradient clipping и Early Stopping.
5. Сохраняет лучшие веса в формате save_pretrained() в weights_finetuned/{Kronos-small,Kronos-base}/.

Пример запуска на RTX 5090 / 4090 / 3090:
    python finetune_kronos.py --data-dir data_history --out-dir weights_finetuned --model both
"""

import argparse
import contextlib
import json
import logging
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import config

if str(config.KRONOS_DIR) not in sys.path:
    sys.path.append(str(config.KRONOS_DIR))
from model import Kronos, KronosTokenizer
from model.kronos import calc_time_stamps

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("KronosFinetune")

SEQ_LEN = 512
PRED_LEN_FOR_NORM = int(getattr(config, "MACRO_PRED_LEN", 16))
CLIP_VAL = 5.0


def _extract_windows_from_df(
    df: pd.DataFrame,
    seq_len: int,
    stride: int,
    symmetric: bool = True,
    context_len: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Нарезает DataFrame на нормированные окна (N, seq_len, 6) и временные метки (N, seq_len, 5).
    Нормализация (mean/std) выполняется СТРОГО по историческому контексту [:context_len]
    (аналогично KronosPredictor на инференсе — без утечки статистик из целевых баров).
    """
    if df is None or len(df) < seq_len:
        return np.empty((0, seq_len, 6), dtype=np.float32), np.empty((0, seq_len, 5), dtype=np.int64)

    ctx_len = context_len if (context_len is not None and 16 <= context_len < seq_len) else (seq_len - PRED_LEN_FOR_NORM)

    ohlc = df[["open", "high", "low", "close"]].to_numpy(dtype=np.float64)
    ts_df = calc_time_stamps(df["timestamps"])
    stamps_all = ts_df[["minute", "hour", "weekday", "day", "month"]].to_numpy(dtype=np.int64)

    x_list: List[np.ndarray] = []
    s_list: List[np.ndarray] = []

    n_total = len(df)
    for start in range(0, n_total - seq_len + 1, stride):
        end = start + seq_len
        win = ohlc[start:end]
        if not np.all(np.isfinite(win)) or np.any(win <= 0.0):
            continue

        ctx_slice = win[:ctx_len]
        mean = ctx_slice.mean(axis=0, keepdims=True)
        std = ctx_slice.std(axis=0, keepdims=True)
        if np.any(std < 1e-9):
            continue

        denom = np.where(std > 0.0, std, np.maximum(np.abs(mean) * 1e-6, 1e-8))
        norm4 = np.clip((win - mean) / denom, -CLIP_VAL, CLIP_VAL).astype(np.float32)
        zeros2 = np.zeros((seq_len, 2), dtype=np.float32)
        norm6 = np.concatenate([norm4, zeros2], axis=1)
        st = stamps_all[start:end]

        x_list.append(norm6)
        s_list.append(st)

        if symmetric:
            # Инвертируем цены: open -> -open, high -> -low, low -> -high, close -> -close
            inv4 = np.stack([-norm4[:, 0], -norm4[:, 2], -norm4[:, 1], -norm4[:, 3]], axis=1)
            inv6 = np.concatenate([inv4, zeros2], axis=1)
            x_list.append(inv6)
            s_list.append(st)

    if not x_list:
        return np.empty((0, seq_len, 6), dtype=np.float32), np.empty((0, seq_len, 5), dtype=np.int64)

    return np.stack(x_list, axis=0), np.stack(s_list, axis=0)


def build_tokenized_dataset(
    data_dir: Path,
    timeframes: Sequence[str],
    tokenizer: KronosTokenizer,
    device: str,
    val_start: pd.Timestamp,
    oos_start: pd.Timestamp,
    stride_1h: int = 8,
    stride_15m: int = 24,
    symmetric: bool = True,
    max_symbols: Optional[int] = None,
    tok_batch_size: int = 256,
    embargo_hours: int = 24,
    server_utc_offset_hours: float = 0.0,
) -> Tuple[TensorDataset, TensorDataset]:
    """
    Загружает CSV из data_dir, строго разделяет на TRAIN (< val_start - embargo) и VAL ([val_start, oos_start)),
    полностью исключая OOS (>= oos_start), и пре-токенизирует окна замороженным токенизатором.
    """
    tokenizer.eval()
    train_s1, train_s2, train_st = [], [], []
    val_s1, val_s2, val_st = [], [], []
    train_cutoff = val_start - pd.Timedelta(hours=max(0, int(embargo_hours)))
    offset_delta = pd.Timedelta(hours=float(server_utc_offset_hours))

    def _encode_chunks(x_arr: np.ndarray, st_arr: np.ndarray, out_s1: list, out_s2: list, out_st: list):
        if len(x_arr) == 0:
            return
        with torch.no_grad():
            for i in range(0, len(x_arr), tok_batch_size):
                xb = torch.from_numpy(x_arr[i : i + tok_batch_size]).to(device, non_blocking=True)
                s1_b, s2_b = tokenizer.encode(xb, half=True)
                out_s1.append(s1_b.cpu().to(torch.int32))
                out_s2.append(s2_b.cpu().to(torch.int32))
                out_st.append(torch.from_numpy(st_arr[i : i + tok_batch_size]).to(torch.int16))

    for tf in timeframes:
        tf_dir = data_dir / tf
        if not tf_dir.is_dir():
            logger.warning(f"Папка {tf_dir} не найдена, пропускаем.")
            continue
        csvs = sorted(tf_dir.glob("*.csv"))
        if max_symbols is not None:
            csvs = csvs[:max_symbols]
        stride = stride_1h if tf == "1h" else stride_15m
        val_stride = max(stride, 12) if tf == "1h" else max(stride, 32)
        ctx_len = int(config.MACRO_LOOKBACK) if tf == "1h" else int(config.MICRO_LOOKBACK)
        # Для 15m (400+16=416) или 1h (496+16=512) нормализуем по точному инференсному окну
        seq_len_tf = SEQ_LEN if tf == "1h" else min(SEQ_LEN, int(config.MICRO_LOOKBACK + config.MICRO_PRED_LEN))

        n_tr_win = 0
        n_va_win = 0
        n_va_syms = 0
        for csv_path in csvs:
            df = pd.read_csv(csv_path)
            df["timestamps"] = pd.to_datetime(df["timestamps"], utc=True).dt.tz_localize(None) - offset_delta
            df = df.sort_values("timestamps").drop_duplicates(subset=["timestamps"], keep="last").reset_index(drop=True)

            # Строгое временное разделение с embargo-зазором (ZERO LEAKAGE в Val и OOS!)
            df_tr = df[df["timestamps"] < train_cutoff].reset_index(drop=True)
            df_va = df[(df["timestamps"] >= val_start) & (df["timestamps"] < oos_start)].reset_index(drop=True)

            if not df_tr.empty:
                assert df_tr["timestamps"].iloc[-1] < train_cutoff
            if not df_va.empty:
                assert df_va["timestamps"].iloc[-1] < oos_start

            # В обучающей выборке сохраняем SEQ_LEN=512 для единой длины батчей, но нормируем по ctx_len
            x_tr, st_tr = _extract_windows_from_df(df_tr, SEQ_LEN, stride=stride, symmetric=symmetric, context_len=ctx_len)
            x_va, st_va = _extract_windows_from_df(df_va, SEQ_LEN, stride=val_stride, symmetric=symmetric, context_len=ctx_len)

            _encode_chunks(x_tr, st_tr, train_s1, train_s2, train_st)
            _encode_chunks(x_va, st_va, val_s1, val_s2, val_st)
            n_tr_win += len(x_tr)
            n_va_win += len(x_va)
            if len(x_va) > 0:
                n_va_syms += 1

        logger.info(
            f"[Dataset {tf}] Инструментов: {len(csvs)} (в Val: {n_va_syms}) | "
            f"Train окон: {n_tr_win:,} | Val окон: {n_va_win:,}"
        )

    if not train_s1:
        raise RuntimeError("Обучающая выборка пуста! Проверьте data_dir и даты val_start / oos_start.")
    if not val_s1:
        raise RuntimeError(
            f"Валидационная выборка [{val_start}..{oos_start}) ПУСТА (меньше {SEQ_LEN} баров на инструмент)! "
            "Расширьте окно валидации (--val-start раньше минимум на 35–45 календарных дней до --oos-start). "
            "Фолбэк на Train запрещён для предотвращения утечки данных."
        )

    tr_ds = TensorDataset(torch.cat(train_s1, dim=0), torch.cat(train_s2, dim=0), torch.cat(train_st, dim=0))
    va_ds = TensorDataset(torch.cat(val_s1, dim=0), torch.cat(val_s2, dim=0), torch.cat(val_st, dim=0))
    return tr_ds, va_ds


def _eval_loss(
    model: Kronos,
    loader: DataLoader,
    device: str,
    amp_ctx_factory,
) -> Tuple[float, float, float]:
    """
    Вычисляет sample-weighted validation loss.
    Каузальность s2 в eval() обеспечивается в MultiHeadCrossAttentionWithRoPE (is_causal = (q_len > 1 and q_len == seq_len)).
    """
    model.eval()
    tot_loss = 0.0
    tot_s1 = 0.0
    tot_s2 = 0.0
    n_samples = 0
    s1_vocab = model.s1_vocab_size
    s2_vocab = 2 ** model.s2_bits

    with torch.no_grad():
        for s1_all, s2_all, st_all in loader:
            bsz = int(s1_all.size(0))
            s1_all = s1_all.to(device, dtype=torch.long, non_blocking=True)
            s2_all = s2_all.to(device, dtype=torch.long, non_blocking=True)
            st_all = st_all.to(device, dtype=torch.long, non_blocking=True)

            s1_in, s2_in, st_in = s1_all[:, :-1], s2_all[:, :-1], st_all[:, :-1, :]
            s1_tgt, s2_tgt = s1_all[:, 1:], s2_all[:, 1:]

            with amp_ctx_factory():
                s1_logits, s2_logits = model(
                    s1_in, s2_in, stamp=st_in, use_teacher_forcing=True, s1_targets=s1_tgt
                )
                l1 = F.cross_entropy(s1_logits.reshape(-1, s1_vocab), s1_tgt.reshape(-1))
                l2 = F.cross_entropy(s2_logits.reshape(-1, s2_vocab), s2_tgt.reshape(-1))
                loss = 0.5 * (l1 + l2)

            tot_loss += float(loss.item()) * bsz
            tot_s1 += float(l1.item()) * bsz
            tot_s2 += float(l2.item()) * bsz
            n_samples += bsz

    if n_samples == 0:
        return 0.0, 0.0, 0.0
    return tot_loss / n_samples, tot_s1 / n_samples, tot_s2 / n_samples


def finetune_one_model(
    model_name: str,
    pretrained_path: str,
    save_dir: Path,
    train_ds: TensorDataset,
    val_ds: TensorDataset,
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    patience: int = 3,
    use_amp: bool = True,
) -> Dict[str, object]:
    logger.info(
        f"\n{'=' * 80}\n"
        f"[FineTune] Старт дообучения {model_name} | Train={len(train_ds):,} | Val={len(val_ds):,} | "
        f"epochs={epochs}, batch={batch_size}, lr={lr}\n{'=' * 80}"
    )
    t0 = time.time()
    model = Kronos.from_pretrained(pretrained_path).to(device)
    s1_vocab = model.s1_vocab_size
    s2_vocab = 2 ** model.s2_bits

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16

    def amp_ctx_factory():
        if use_amp and use_cuda:
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return contextlib.nullcontext()

    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and use_cuda and amp_dtype == torch.float16))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, pin_memory=use_cuda)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=use_cuda)

    # Исключаем Norm / bias / Embedding из weight_decay
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name.lower() or "bias" in name.lower() or "emb" in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Базовый val_loss до обучения (каузальный eval без утечки s2_tgt!)
    init_val, init_s1, init_s2 = _eval_loss(model, val_loader, device, amp_ctx_factory)
    logger.info(f"[{model_name}] Baseline Val Loss (до обучения): {init_val:.4f} (s1={init_s1:.4f}, s2={init_s2:.4f})")

    best_val = init_val
    improved_any = False
    bad_epochs = 0
    history = []
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        n_samples = 0

        for s1_all, s2_all, st_all in train_loader:
            bsz = int(s1_all.size(0))
            s1_all = s1_all.to(device, dtype=torch.long, non_blocking=True)
            s2_all = s2_all.to(device, dtype=torch.long, non_blocking=True)
            st_all = st_all.to(device, dtype=torch.long, non_blocking=True)

            s1_in, s2_in, st_in = s1_all[:, :-1], s2_all[:, :-1], st_all[:, :-1, :]
            s1_tgt, s2_tgt = s1_all[:, 1:], s2_all[:, 1:]

            optimizer.zero_grad(set_to_none=True)
            with amp_ctx_factory():
                s1_logits, s2_logits = model(
                    s1_in, s2_in, stamp=st_in, use_teacher_forcing=True, s1_targets=s1_tgt
                )
                l1 = F.cross_entropy(s1_logits.reshape(-1, s1_vocab), s1_tgt.reshape(-1))
                l2 = F.cross_entropy(s2_logits.reshape(-1, s2_vocab), s2_tgt.reshape(-1))
                loss = 0.5 * (l1 + l2)

            if scaler.is_enabled():
                prev_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                # Не двигаем LR schedule, если шаг оптимизатора был пропущен из-за fp16 overflow
                if scaler.get_scale() >= prev_scale:
                    scheduler.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                scheduler.step()

            tr_loss_sum += float(loss.item()) * bsz
            n_samples += bsz

        tr_loss = tr_loss_sum / max(1, n_samples)
        val_loss, val_s1, val_s2 = _eval_loss(model, val_loader, device, amp_ctx_factory)
        ep_sec = round(time.time() - ep_t0, 1)
        cur_lr = scheduler.get_last_lr()[0]

        improved = val_loss < best_val - 1e-4
        if improved:
            best_val = val_loss
            improved_any = True
            bad_epochs = 0
            model.save_pretrained(str(save_dir))
            marker = " [BEST SAVED]"
        else:
            bad_epochs += 1
            marker = f" [no improve {bad_epochs}/{patience}]"

        logger.info(
            f"[{model_name}] Epoch {epoch}/{epochs} ({ep_sec}s) | "
            f"Train={tr_loss:.4f} | Val={val_loss:.4f} (s1={val_s1:.4f}, s2={val_s2:.4f}) | "
            f"LR={cur_lr:.2e}{marker}"
        )
        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_s1": round(val_s1, 5),
            "val_s2": round(val_s2, 5),
            "lr": cur_lr,
            "elapsed_sec": ep_sec,
            "improved": improved,
        })

        if bad_epochs >= patience:
            logger.info(f"[{model_name}] Early stopping на эпохе {epoch} (лучший Val Loss={best_val:.4f}).")
            break

    if not improved_any:
        logger.warning(f"[{model_name}] Ни одна эпоха не улучшила Baseline Val Loss — чекпоинт не перезаписан.")

    total_sec = round(time.time() - t0, 1)
    return {
        "model": model_name,
        "init_val_loss": round(init_val, 5),
        "best_val_loss": round(best_val, 5),
        "val_improvement": round(init_val - best_val, 5),
        "saved_improved": improved_any,
        "elapsed_seconds": total_sec,
        "save_dir": str(save_dir),
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description="Symmetric Fine-Tuning of Kronos-small & Kronos-base on Forex/Metals/Indices")
    parser.add_argument("--data-dir", type=str, default=str(config.BASE_DIR / "data_history"))
    parser.add_argument("--out-dir", type=str, default=str(config.BASE_DIR / "weights_finetuned"))
    parser.add_argument("--model", type=str, choices=("small", "base", "both"), default="both")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--val-start", type=str, default="2026-08-15", help="Начало валидации (>= 35 дней до oos-start, чтобы все металлы/индексы попали в 1h Val)")
    parser.add_argument("--oos-start", type=str, default="2026-10-01", help="Начало нетронутого OOS теста (Val строго < oos-start)")
    parser.add_argument("--embargo-hours", type=int, default=24, help="Purge/embargo зазор между Train и Val (часы)")
    parser.add_argument("--server-utc-offset", type=float, default=0.0, help="Сдвиг часов для старых CSV в серверном времени MT5 (напр. 2 или 3; 0 для новых UTC CSV)")
    parser.add_argument("--epochs-small", type=int, default=8)
    parser.add_argument("--epochs-base", type=int, default=6)
    parser.add_argument("--batch-small", type=int, default=128)
    parser.add_argument("--batch-base", type=int, default=64)
    parser.add_argument("--lr-small", type=float, default=3e-5)
    parser.add_argument("--lr-base", type=float, default=1.5e-5)
    parser.add_argument("--stride-1h", type=int, default=8)
    parser.add_argument("--stride-15m", type=int, default=24)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-symbols", type=int, default=None, help="Ограничить число инструментов (для быстрого теста)")
    parser.add_argument("--no-symmetric", action="store_true", help="Отключить зеркальную симметричную аугментацию")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_start = pd.Timestamp(args.val_start)
    oos_start = pd.Timestamp(args.oos_start)
    symmetric = not args.no_symmetric

    logger.info(
        f"Kronos Fine-Tuning | device={device} | model={args.model} | symmetric={symmetric} | "
        f"Train < {args.val_start} (-{args.embargo_hours}h embargo) | Val [{args.val_start}..{args.oos_start}) | OOS >= {args.oos_start}"
    )

    tokenizer = KronosTokenizer.from_pretrained(config.TOKENIZER_PATH).to(device)
    tokenizer.eval()

    # Делаем папку out_dir самодостаточной: копируем замороженный токенизатор
    dst_tok_dir = out_dir / "Kronos-Tokenizer-base"
    if not dst_tok_dir.is_dir() and Path(config.TOKENIZER_PATH).is_dir():
        shutil.copytree(config.TOKENIZER_PATH, dst_tok_dir)

    report: Dict[str, object] = {
        "device": device,
        "symmetric_augmentation": symmetric,
        "val_start": args.val_start,
        "oos_start": args.oos_start,
        "embargo_hours": args.embargo_hours,
        "server_utc_offset": args.server_utc_offset,
        "models": {},
    }

    if args.model in ("small", "both"):
        tr_1h, va_1h = build_tokenized_dataset(
            data_dir=data_dir,
            timeframes=("1h",),
            tokenizer=tokenizer,
            device=device,
            val_start=val_start,
            oos_start=oos_start,
            stride_1h=args.stride_1h,
            stride_15m=args.stride_15m,
            symmetric=symmetric,
            max_symbols=args.max_symbols,
            embargo_hours=args.embargo_hours,
            server_utc_offset_hours=args.server_utc_offset,
        )
        res_small = finetune_one_model(
            model_name="Kronos-small",
            pretrained_path=config.SMALL_MODEL_PATH,
            save_dir=out_dir / "Kronos-small",
            train_ds=tr_1h,
            val_ds=va_1h,
            device=device,
            epochs=args.epochs_small,
            batch_size=args.batch_small,
            lr=args.lr_small,
            patience=args.patience,
            use_amp=not args.no_amp,
        )
        report["models"]["Kronos-small"] = res_small

    if args.model in ("base", "both"):
        tr_mtf, va_mtf = build_tokenized_dataset(
            data_dir=data_dir,
            timeframes=("1h", "15m"),
            tokenizer=tokenizer,
            device=device,
            val_start=val_start,
            oos_start=oos_start,
            stride_1h=args.stride_1h,
            stride_15m=args.stride_15m,
            symmetric=symmetric,
            max_symbols=args.max_symbols,
            embargo_hours=args.embargo_hours,
            server_utc_offset_hours=args.server_utc_offset,
        )
        res_base = finetune_one_model(
            model_name="Kronos-base",
            pretrained_path=config.BASE_MODEL_PATH,
            save_dir=out_dir / "Kronos-base",
            train_ds=tr_mtf,
            val_ds=va_mtf,
            device=device,
            epochs=args.epochs_base,
            batch_size=args.batch_base,
            lr=args.lr_base,
            patience=args.patience,
            use_amp=not args.no_amp,
        )
        report["models"]["Kronos-base"] = res_base

    summary_path = out_dir / "finetune_report.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Готово! Отчет по дообучению сохранен в {summary_path}")


if __name__ == "__main__":
    main()
