#!/usr/bin/env python3
"""
train_ksm.py — Dedicated Multi-Domain Trainer for BioBrain KSM-20B-V3
Trains continuously on Coding (Python), Business/Finance, Chatting/Dialogue, and Reasoning!
"""
import argparse
import os
import random
import time

from neural_lang import SelfTrainedLangCortex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="/root/checkpoints")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    # Disable the slow 3s background loop inside KSM so this dedicated trainer controls pacing cleanly
    os.environ["VISUAL_PRIORITY_MODE"] = "1"

    ksm = SelfTrainedLangCortex()
    ksm.bootstrap("data", "data", ckpt_dir=args.ckpt_dir, epochs=1)
    print("KSM-20B-V3 ready:", ksm.snapshot(), flush=True)

    # Dedicated non-evicting buffers for real human chat (OpenAssistant/oasst1) + exact arithmetic
    math_chat_buf = []
    human_chat_buf = []

    def _seed_extra_chat_and_math():
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        # Include small everyday arithmetic (0..20) heavily + larger arithmetic (0..200)
        for a in range(0, 21):
            for b in range(0, 21):
                math_chat_buf.append(f"[Chat] User: What is {a}+{b}\nAssistant: {a} + {b} = {a + b}.")
                math_chat_buf.append(f"[Chat] User: What is {a} + {b}?\nAssistant: {a + b}.")
        for _ in range(2000):
            op = random.choice(["+", "-", "*"])
            if op == "*":
                a, b = random.randint(0, 25), random.randint(0, 25)
                ans = a * b
            elif op == "-":
                a, b = random.randint(1, 200), random.randint(0, 150)
                ans = a - b
            else:
                a, b = random.randint(0, 200), random.randint(0, 200)
                ans = a + b
            q_fmt = random.choice([f"What is {a} {op} {b}?", f"What is {a}{op}{b}", f"Compute {a} {op} {b}"])
            math_chat_buf.append(f"[Chat] User: {q_fmt}\nAssistant: {a} {op} {b} = {ans}.")
        try:
            from datasets import load_dataset
            ds = load_dataset("OpenAssistant/oasst1", split="train", streaming=True, token=False)
            msgs = {}
            for row in ds:
                if row.get("lang") != "en":
                    continue
                mid = row.get("message_id")
                pid = row.get("parent_id")
                role = row.get("role")
                txt = (row.get("text") or "").strip()
                if not txt or len(txt) < 3:
                    continue
                msgs[mid] = (role, txt[:600])
                if role == "assistant" and pid in msgs and msgs[pid][0] == "prompter":
                    human_chat_buf.append(f"[Chat] User: {msgs[pid][1][:300]}\nAssistant: {txt[:900]}")
                    if len(human_chat_buf) >= 8000:
                        break
            print(f"KSM-20B-V3 loaded {len(human_chat_buf):,} OpenAssistant chat turns + {len(math_chat_buf):,} math pairs (dedicated buffers)!", flush=True)
        except Exception as e:
            print(f"KSM extra chat seed note: {e}", flush=True)

    import threading
    threading.Thread(target=_seed_extra_chat_and_math, daemon=True).start()

    # Wait briefly for initial multi-domain HF samples to stream in
    t_wait = time.time()
    while (len(getattr(ksm, "python_corpus", [])) < 100 or len(ksm.corpus_lines) < 200) and (time.time() - t_wait < 45):
        time.sleep(2.0)

    t0 = time.time()
    step_i = 0
    while ksm.train_steps < args.steps:
        py_buf = getattr(ksm, "python_corpus", [])
        # Balanced 4-way mix: 35% Python, 25% OpenAssistant Human Chat, 15% Neural Arithmetic, 25% Business/Alpaca/Dolly
        slot = step_i % 20
        if slot < 7 and len(py_buf) >= args.batch_size:
            with ksm.lock:
                s_before = ksm.train_steps
                batch = random.sample(py_buf, args.batch_size)
                ksm._train_batch_list(batch, epochs=1, batch_size=args.batch_size)
                if ksm.train_steps > s_before:
                    ksm.python_train_steps += 1
        elif slot < 12 and len(human_chat_buf) >= args.batch_size:
            with ksm.lock:
                ksm._train_batch_list(random.sample(human_chat_buf, args.batch_size), epochs=1, batch_size=args.batch_size)
        elif slot < 15 and len(math_chat_buf) >= args.batch_size:
            with ksm.lock:
                ksm._train_batch_list(random.sample(math_chat_buf, args.batch_size), epochs=1, batch_size=args.batch_size)
        elif len(ksm.corpus_lines) >= args.batch_size:
            ksm.replay_step(batch_size=args.batch_size)
        else:
            time.sleep(1.0)
            continue

        step_i += 1
        if step_i % 25 == 0:
            snap = ksm.snapshot()
            print(
                f"[KSM step={snap['train_steps']} py={snap['python_train_steps']} "
                f"loss={snap['loss_ema']:.3f} ppl={snap['perplexity']:.1f} "
                f"py_samps={snap['python_code_samples']} biz_chat={len(ksm.corpus_lines)}] ({time.time()-t0:.0f}s)",
                flush=True,
            )
        if step_i % args.save_every == 0:
            ksm.save_checkpoint(args.ckpt_dir)
            print(f"Saved KSM-20B-V3 checkpoint at step {ksm.train_steps}", flush=True)
        # Gentle yield so V6-1B shares the 48GB L20 smoothly with zero contention
        time.sleep(0.05)


if __name__ == "__main__":
    main()
