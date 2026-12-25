import os
import time

try:
    import torch
except Exception:
    torch = None


def preserve(path, reason):
    if not os.path.exists(path):
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = f"{path}.unloaded-{stamp}"
    n = 1
    while os.path.exists(dest):
        n += 1
        dest = f"{path}.unloaded-{stamp}-{n}"
    try:
        os.replace(path, dest)
    except OSError as e:
        print(f"could not set aside {path} ({e}); autosave may overwrite it", flush=True)
        return None
    print(f"kept unloadable checkpoint as {dest} ({reason})", flush=True)
    return dest


def load(path):
    if torch is None or not path or not os.path.isfile(path):
        return None
    trusted = os.environ.get("BIO_TRUST_CHECKPOINTS") == "1"
    try:
        data = torch.load(path, map_location="cpu", weights_only=not trusted)
    except Exception as e:
        hint = "" if trusted else "; set BIO_TRUST_CHECKPOINTS=1 only if you made this file"
        preserve(path, f"{type(e).__name__}: {str(e)[:160]}{hint}")
        return None
    if not isinstance(data, dict):
        preserve(path, "not a checkpoint dict")
        return None
    return data
