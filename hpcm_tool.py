import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision.transforms import ToTensor


APP_NAME = "HPCM Tool"
CONTAINER_EXT = ".hpcm"
CONTAINER_MAGIC = b"HPCMBIT1"
MODEL_CHOICES = ["HPCM_Base", "HPCM_Large", "HPCM_Base_PhiContext"]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def runtime_root() -> Optional[Path]:
    if hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS"))
    return None


def ensure_runtime_paths():
    for root in (app_root(), runtime_root()):
        if root and str(root) not in sys.path:
            sys.path.insert(0, str(root))


ensure_runtime_paths()


def user_data_root() -> Path:
    candidates = [
        Path(os.getenv("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "HPCMTool",
        app_root() / ".hpcm_user",
    ]
    for out in candidates:
        try:
            out.mkdir(parents=True, exist_ok=True)
            return out
        except Exception:
            continue
    raise PermissionError("Unable to create HPCM settings directory.")


def settings_path() -> Path:
    return user_data_root() / "settings.json"


def user_checkpoint_dir() -> Path:
    out = user_data_root() / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    return out


def sanitize_filename(name: str) -> str:
    base = Path(name).name
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return base or "image"


def format_bytes(n: float) -> str:
    return f"{(n / 1024.0):.2f} KB"


def format_pct(orig: float, new: float) -> str:
    if orig <= 0:
        return "n/a"
    pct = ((orig - new) / orig) * 100.0
    return f"{pct:.2f}% smaller" if pct >= 0 else f"{abs(pct):.2f}% larger"


def get_scale_table(min_scale: float = 0.12, max_scale: float = 64.0, levels: int = 60) -> torch.Tensor:
    return torch.exp(torch.linspace(math.log(min_scale), math.log(max_scale), levels))


def pad(x: torch.Tensor, p: int = 2**6) -> torch.Tensor:
    h, w = x.size(2), x.size(3)
    H = (h + p - 1) // p * p
    W = (w + p - 1) // p * p
    left = (W - w) // 2
    right = W - w - left
    top = (H - h) // 2
    bottom = H - h - top
    return F.pad(x, (left, right, top, bottom), mode="constant", value=0)


def crop(x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    H, W = x.size(2), x.size(3)
    h, w = size
    left = (W - w) // 2
    right = W - w - left
    top = (H - h) // 2
    bottom = H - h - top
    return F.pad(x, (-left, -right, -top, -bottom), mode="constant", value=0)


class SettingsStore:
    DEFAULTS = {
        "default_model": "HPCM_Large",
        "default_checkpoint": "",
        "device_preference": "auto",
    }

    def __init__(self, path: Path):
        self.path = path

    def load(self) -> Dict[str, str]:
        data = dict(self.DEFAULTS)
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k in self.DEFAULTS:
                        if k in raw and isinstance(raw[k], str):
                            data[k] = raw[k]
            except Exception:
                pass
        return data

    def save(self, data: Dict[str, str]):
        merged = dict(self.DEFAULTS)
        for k in merged:
            merged[k] = str(data.get(k, merged[k]))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(merged, indent=2, ensure_ascii=True), encoding="utf-8")


class HPCMBackend:
    def __init__(self, settings_store: SettingsStore):
        self.settings_store = settings_store
        self.settings = self.settings_store.load()
        self.device = self._resolve_device(self.settings.get("device_preference", "auto"))
        self._model_cache: Dict[Tuple[str, str, str], torch.nn.Module] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _resolve_device(pref: str) -> torch.device:
        p = (pref or "auto").lower()
        if p == "cpu":
            return torch.device("cpu")
        if p == "cuda":
            if torch.cuda.is_available():
                return torch.device("cuda")
            raise RuntimeError("Device preference is CUDA, but CUDA is not available.")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def apply_settings(self, settings: Dict[str, str]):
        self.settings = dict(settings)
        self.device = self._resolve_device(self.settings.get("device_preference", "auto"))
        self._model_cache.clear()

    def ensure_coder_available(self):
        from src.entropy_models import ubransEncoder, ubransDecoder

        if ubransEncoder is None or ubransDecoder is None:
            raise RuntimeError(
                "Arithmetic coder extensions are not available. Required files are missing: "
                "_CXX*.pyd and unbounded_ans*.pyd under src/entropy_models."
            )

    def checkpoint_search_roots(self) -> List[Path]:
        roots = [
            user_checkpoint_dir(),
            Path.cwd() / "output",
            app_root() / "output",
            app_root().parent / "output",
            app_root() / "checkpoints",
        ]
        rr = runtime_root()
        if rr:
            roots.append(rr / "checkpoints")

        unique = []
        seen = set()
        for root in roots:
            try:
                rp = root.resolve()
            except Exception:
                rp = root
            key = str(rp).lower()
            if key not in seen and root.exists():
                seen.add(key)
                unique.append(root)
        return unique

    def checkpoint_candidates(self) -> List[str]:
        out = []
        seen = set()
        for root in self.checkpoint_search_roots():
            for ckpt in root.rglob("*.pth.tar"):
                p = str(ckpt.resolve())
                key = p.lower()
                if key in seen:
                    continue
                seen.add(key)
                out.append(p)
        out.sort(key=lambda p: Path(p).name.lower())
        return out

    def default_checkpoint(self) -> str:
        saved = self.settings.get("default_checkpoint", "").strip()
        if saved and Path(saved).is_file():
            return str(Path(saved).resolve())
        candidates = self.checkpoint_candidates()
        if not candidates:
            return ""
        best_named = [p for p in candidates if Path(p).name.lower() == "epoch_best.pth.tar"]
        pool = best_named if best_named else candidates
        pool.sort(key=lambda p: Path(p).stat().st_mtime, reverse=True)
        return pool[0]

    def _candidate_paths_from_ref(self, ref: str) -> List[Path]:
        candidates = []
        ref = ref.strip()
        if not ref:
            return candidates

        p = Path(ref)
        if p.is_file():
            candidates.append(p)

        for root in self.checkpoint_search_roots():
            candidates.append(root / ref)
            candidates.append(root / p.name)
        return candidates

    def resolve_checkpoint(self, checkpoint_ref: str, checkpoint_name: str = "") -> Path:
        attempts = []
        checked = set()

        def check_path(path: Path) -> Optional[Path]:
            try:
                rp = path.resolve()
            except Exception:
                rp = path
            key = str(rp).lower()
            if key in checked:
                return None
            checked.add(key)
            attempts.append(str(rp))
            if path.is_file():
                return rp
            return None

        for candidate in self._candidate_paths_from_ref(checkpoint_ref):
            found = check_path(candidate)
            if found:
                return found

        if checkpoint_name:
            for root in self.checkpoint_search_roots():
                found = check_path(root / checkpoint_name)
                if found:
                    return found

        saved_default = self.settings.get("default_checkpoint", "").strip()
        if saved_default:
            found = check_path(Path(saved_default))
            if found:
                return found

        auto_default = self.default_checkpoint()
        if auto_default:
            found = check_path(Path(auto_default))
            if found:
                return found

        lines = "\n".join(f"  - {x}" for x in attempts[:30])
        raise FileNotFoundError(
            "Checkpoint could not be resolved.\n"
            f"Input ref: {checkpoint_ref or '(empty)'}\n"
            f"Checkpoint name: {checkpoint_name or '(empty)'}\n"
            "Tried paths:\n"
            f"{lines if lines else '  - (no candidates)'}"
        )

    def load_model(self, model_name: str, checkpoint_ref: str, checkpoint_name: str = ""):
        if model_name not in MODEL_CHOICES:
            raise ValueError(f"Unsupported model: {model_name}")

        self.ensure_coder_available()
        ckpt_path = self.resolve_checkpoint(checkpoint_ref, checkpoint_name)
        key = (model_name, str(ckpt_path), str(self.device))

        with self._lock:
            if key in self._model_cache:
                return self._model_cache[key], ckpt_path

            import importlib

            module = importlib.import_module(f".{model_name}", "src.models")
            model = module.HPCM()

            state = torch.load(str(ckpt_path), map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
                state = state["state_dict"]

            try:
                model.load_state_dict(state, strict=True)
            except RuntimeError:
                fixed = {}
                for k, v in state.items():
                    fixed[k[7:] if k.startswith("module.") else k] = v
                model.load_state_dict(fixed, strict=True)

            model.update(get_scale_table())
            model = model.to(self.device)
            model.eval()

            self._model_cache[key] = model
            return model, ckpt_path

    @staticmethod
    def pack_container(meta: Dict[str, object], y_stream: bytes, z_stream: bytes) -> bytes:
        header = dict(meta)
        header["y_len"] = len(y_stream)
        header["z_len"] = len(z_stream)
        header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return CONTAINER_MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + y_stream + z_stream

    @staticmethod
    def unpack_container(container: bytes) -> Tuple[Dict[str, object], bytes, bytes]:
        if len(container) < len(CONTAINER_MAGIC) + 4 or not container.startswith(CONTAINER_MAGIC):
            raise ValueError("Invalid .hpcm file: bad magic header.")
        idx = len(CONTAINER_MAGIC)
        header_len = struct.unpack("<I", container[idx:idx + 4])[0]
        idx += 4
        if header_len <= 0 or idx + header_len > len(container):
            raise ValueError("Invalid .hpcm file: malformed JSON header length.")

        header_raw = container[idx:idx + header_len]
        idx += header_len
        try:
            header = json.loads(header_raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError("Invalid .hpcm file: JSON header parse failed.") from exc

        y_len = int(header.get("y_len", 0))
        z_len = int(header.get("z_len", 0))
        if y_len < 0 or z_len < 0 or idx + y_len + z_len > len(container):
            raise ValueError("Invalid .hpcm file: payload stream lengths are invalid.")

        y_stream = container[idx:idx + y_len]
        idx += y_len
        z_stream = container[idx:idx + z_len]
        return header, y_stream, z_stream

    @staticmethod
    def tensor_to_pil_rgb(x: torch.Tensor) -> Image.Image:
        x_np = x.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        arr = (x_np * 255.0).clip(0, 255).round().astype("uint8")
        return Image.fromarray(arr, mode="RGB")

    def encode_image(self, image_path: Path, model_name: str, checkpoint_ref: str, output_hpcm: Path) -> Dict[str, str]:
        if image_path.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(f"Unsupported input extension: {image_path.suffix}")

        try:
            image = Image.open(image_path).convert("RGB")
        except UnidentifiedImageError as exc:
            raise ValueError(f"Failed to open image: {image_path}") from exc

        model, ckpt_path = self.load_model(model_name, checkpoint_ref, Path(checkpoint_ref).name)

        x = ToTensor()(image).unsqueeze(0).to(self.device)
        h, w = x.size(2), x.size(3)
        x_pad = pad(x, 256)

        with torch.no_grad():
            out_enc = model.compress(x_pad)

        y_stream = out_enc["strings"][0]
        z_stream = out_enc["strings"][1]
        shape_h = int(out_enc["shape"][0])
        shape_w = int(out_enc["shape"][1])
        y_bytes = len(y_stream)
        z_bytes = len(z_stream)
        raw_bytes = y_bytes + z_bytes
        raw_bpp = (raw_bytes * 8.0) / (h * w)

        meta = {
            "version": 2,
            "model_name": model_name,
            "checkpoint_ref": ckpt_path.name,
            "checkpoint_name": ckpt_path.name,
            "orig_h": int(h),
            "orig_w": int(w),
            "shape_h": shape_h,
            "shape_w": shape_w,
            "original_size": int(image_path.stat().st_size),
            "created_unix": int(time.time()),
        }
        blob = self.pack_container(meta, y_stream, z_stream)
        output_hpcm.parent.mkdir(parents=True, exist_ok=True)
        output_hpcm.write_bytes(blob)

        orig_size = float(image_path.stat().st_size)
        container_size = float(output_hpcm.stat().st_size)

        return {
            "mode": "Native HPCM Bitstream",
            "image": str(image_path),
            "out": str(output_hpcm),
            "model": model_name,
            "checkpoint": str(ckpt_path),
            "device": str(self.device),
            "size": f"{image.width} x {image.height}",
            "raw_kb": format_bytes(raw_bytes),
            "container_kb": format_bytes(container_size),
            "orig_kb": format_bytes(orig_size),
            "raw_bpp": f"{raw_bpp:.4f}",
            "raw_pct": format_pct(orig_size, raw_bytes),
            "container_pct": format_pct(orig_size, container_size),
            "y_bytes": str(y_bytes),
            "z_bytes": str(z_bytes),
        }

    def decode_hpcm(self, hpcm_path: Path) -> Tuple[Image.Image, Dict[str, str]]:
        blob = hpcm_path.read_bytes()
        header, y_stream, z_stream = self.unpack_container(blob)

        model_name = str(header.get("model_name", "")).strip() or self.settings.get("default_model", "HPCM_Large")
        if model_name not in MODEL_CHOICES:
            raise ValueError(f"Unsupported model in container: {model_name}")

        ckpt_ref = str(header.get("checkpoint_ref", "") or header.get("checkpoint", "")).strip()
        ckpt_name = str(header.get("checkpoint_name", "")).strip() or Path(ckpt_ref).name
        model, ckpt_path = self.load_model(model_name, ckpt_ref, ckpt_name)

        orig_h = int(header.get("orig_h", 0))
        orig_w = int(header.get("orig_w", 0))
        shape_h = int(header.get("shape_h", 0))
        shape_w = int(header.get("shape_w", 0))
        if min(orig_h, orig_w, shape_h, shape_w) <= 0:
            raise ValueError("Container is missing valid shape metadata.")

        with torch.no_grad():
            out_dec = model.decompress([y_stream, z_stream], (shape_h, shape_w))
            x_hat = crop(out_dec["x_hat"], (orig_h, orig_w)).clamp(0, 1)

        img = self.tensor_to_pil_rgb(x_hat)
        raw_bytes = len(y_stream) + len(z_stream)
        raw_bpp = (raw_bytes * 8.0) / (orig_h * orig_w)
        container_size = float(hpcm_path.stat().st_size)
        orig_size = float(header.get("original_size", 0)) if int(header.get("original_size", 0)) > 0 else None

        stats = {
            "mode": "Native HPCM Bitstream -> Image",
            "hpcm": str(hpcm_path),
            "model": model_name,
            "checkpoint": str(ckpt_path),
            "device": str(self.device),
            "size": f"{orig_w} x {orig_h}",
            "raw_kb": format_bytes(raw_bytes),
            "container_kb": format_bytes(container_size),
            "orig_kb": format_bytes(orig_size) if orig_size is not None else "n/a",
            "raw_bpp": f"{raw_bpp:.4f}",
            "raw_pct": format_pct(orig_size, raw_bytes) if orig_size is not None else "n/a",
            "container_pct": format_pct(orig_size, container_size) if orig_size is not None else "n/a",
            "y_bytes": str(len(y_stream)),
            "z_bytes": str(len(z_stream)),
        }
        return img, stats


class HPCMToolUI(tk.Tk):
    def __init__(self, backend: HPCMBackend, settings_store: SettingsStore, initial_image: Optional[Path] = None):
        super().__init__()
        self.backend = backend
        self.settings_store = settings_store

        self.title(APP_NAME)
        self.geometry("980x760")
        self.minsize(900, 680)

        self.var_status = tk.StringVar(value=f"Device: {self.backend.device}")
        self.var_enc_image = tk.StringVar(value=str(initial_image) if initial_image else "")
        self.var_enc_output = tk.StringVar(value=str(initial_image.with_suffix(CONTAINER_EXT)) if initial_image else "")
        self.var_enc_model = tk.StringVar(value=self.backend.settings.get("default_model", "HPCM_Large"))
        self.var_enc_ckpt = tk.StringVar(value=self.backend.default_checkpoint())
        self.var_dec_hpcm = tk.StringVar()

        self.var_set_model = tk.StringVar(value=self.backend.settings.get("default_model", "HPCM_Large"))
        self.var_set_ckpt = tk.StringVar(value=self.backend.settings.get("default_checkpoint", self.backend.default_checkpoint()))
        self.var_set_device = tk.StringVar(value=self.backend.settings.get("device_preference", "auto"))

        self._setup_style()
        self._build_ui()
        self.refresh_checkpoint_lists()

    def _setup_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TLabel", padding=2)
        style.configure("TButton", padding=(10, 6))
        style.configure("Tab.TFrame", padding=12)

    def _build_ui(self):
        root = ttk.Frame(self, padding=12)
        root.pack(fill=tk.BOTH, expand=True)

        ttk.Label(root, text="HPCM Image Codec", font=("Segoe UI", 14, "bold")).pack(anchor="w")

        notebook = ttk.Notebook(root)
        notebook.pack(fill=tk.BOTH, expand=True, pady=(8, 10))

        self.tab_encode = ttk.Frame(notebook, style="Tab.TFrame")
        self.tab_decode = ttk.Frame(notebook, style="Tab.TFrame")
        self.tab_settings = ttk.Frame(notebook, style="Tab.TFrame")
        notebook.add(self.tab_encode, text="Encode")
        notebook.add(self.tab_decode, text="Decode")
        notebook.add(self.tab_settings, text="Settings")

        self._build_encode_tab()
        self._build_decode_tab()
        self._build_settings_tab()

        log_frame = ttk.LabelFrame(root, text="Activity")
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.log_text = ScrolledText(log_frame, height=10, wrap=tk.WORD)
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.log_text.configure(state=tk.DISABLED)

        ttk.Label(root, textvariable=self.var_status).pack(fill=tk.X, pady=(8, 0))

    def _build_encode_tab(self):
        frame = self.tab_encode
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Input image").grid(row=0, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.var_enc_image).grid(row=0, column=1, sticky="ew", padx=(8, 8))
        ttk.Button(frame, text="Browse", command=self.pick_encode_image).grid(row=0, column=2, sticky="ew")

        ttk.Label(frame, text="Model").grid(row=1, column=0, sticky="w", pady=(10, 0))
        ttk.Combobox(frame, textvariable=self.var_enc_model, values=MODEL_CHOICES, state="readonly").grid(
            row=1, column=1, sticky="w", padx=(8, 8), pady=(10, 0)
        )

        ttk.Label(frame, text="Checkpoint (.pth.tar)").grid(row=2, column=0, sticky="w", pady=(10, 0))
        self.ckpt_encode_combo = ttk.Combobox(frame, textvariable=self.var_enc_ckpt)
        self.ckpt_encode_combo.grid(row=2, column=1, sticky="ew", padx=(8, 8), pady=(10, 0))

        ckpt_buttons = ttk.Frame(frame)
        ckpt_buttons.grid(row=2, column=2, sticky="ew", pady=(10, 0))
        ttk.Button(ckpt_buttons, text="Refresh", command=self.refresh_checkpoint_lists).pack(fill=tk.X)
        ttk.Button(ckpt_buttons, text="Browse", command=self.pick_encode_ckpt).pack(fill=tk.X, pady=(6, 0))

        ttk.Label(frame, text="Output .hpcm").grid(row=3, column=0, sticky="w", pady=(10, 0))
        ttk.Entry(frame, textvariable=self.var_enc_output).grid(row=3, column=1, sticky="ew", padx=(8, 8), pady=(10, 0))
        ttk.Button(frame, text="Save As", command=self.pick_encode_output).grid(row=3, column=2, sticky="ew", pady=(10, 0))

        ttk.Button(frame, text="Encode Image", command=self.encode_current).grid(row=4, column=1, sticky="w", pady=(14, 0))

    def _build_decode_tab(self):
        frame = self.tab_decode
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Input .hpcm").grid(row=0, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.var_dec_hpcm).grid(row=0, column=1, sticky="ew", padx=(8, 8))
        ttk.Button(frame, text="Browse", command=self.pick_decode_hpcm).grid(row=0, column=2, sticky="ew")

        buttons = ttk.Frame(frame)
        buttons.grid(row=1, column=1, sticky="w", pady=(14, 0))
        ttk.Button(buttons, text="Decode and Open", command=self.decode_and_open_current).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Decode and Save PNG", command=self.decode_and_save_current).pack(side=tk.LEFT, padx=(8, 0))

    def _build_settings_tab(self):
        frame = self.tab_settings
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Default model").grid(row=0, column=0, sticky="w")
        ttk.Combobox(frame, textvariable=self.var_set_model, values=MODEL_CHOICES, state="readonly").grid(
            row=0, column=1, sticky="w", padx=(8, 8)
        )

        ttk.Label(frame, text="Default checkpoint").grid(row=1, column=0, sticky="w", pady=(10, 0))
        self.ckpt_settings_combo = ttk.Combobox(frame, textvariable=self.var_set_ckpt)
        self.ckpt_settings_combo.grid(row=1, column=1, sticky="ew", padx=(8, 8), pady=(10, 0))
        ttk.Button(frame, text="Browse", command=self.pick_settings_ckpt).grid(row=1, column=2, sticky="ew", pady=(10, 0))

        ttk.Label(frame, text="Device preference").grid(row=2, column=0, sticky="w", pady=(10, 0))
        ttk.Combobox(frame, textvariable=self.var_set_device, values=["auto", "cpu", "cuda"], state="readonly").grid(
            row=2, column=1, sticky="w", padx=(8, 8), pady=(10, 0)
        )

        actions = ttk.Frame(frame)
        actions.grid(row=3, column=1, sticky="w", pady=(14, 0))
        ttk.Button(actions, text="Import .pth.tar", command=self.import_checkpoint).pack(side=tk.LEFT)
        ttk.Button(actions, text="Save Settings", command=self.save_settings).pack(side=tk.LEFT, padx=(8, 0))

        ttk.Label(
            frame,
            text=(
                "Imported checkpoints are copied into your user profile and remain available for "
                "Explorer right-click decode."
            ),
            foreground="#4a4a4a",
            wraplength=680,
            justify="left",
        ).grid(row=4, column=0, columnspan=3, sticky="w", pady=(14, 0))

    def log(self, message: str):
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, message.rstrip() + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def show_error(self, title: str, exc: Exception, context: str):
        tb = traceback.format_exc()
        msg = f"{context}\n\nError type: {type(exc).__name__}\nError detail: {exc}"
        if tb and "Traceback" in tb:
            msg += "\n\nTraceback:\n" + tb
        messagebox.showerror(title, msg)
        self.log(msg)
        self.var_status.set(context)

    def refresh_checkpoint_lists(self):
        values = self.backend.checkpoint_candidates()
        self.ckpt_encode_combo["values"] = values
        self.ckpt_settings_combo["values"] = values
        if not self.var_enc_ckpt.get() and values:
            self.var_enc_ckpt.set(values[0])
        if not self.var_set_ckpt.get() and values:
            self.var_set_ckpt.set(values[0])
        self.log(f"Discovered {len(values)} checkpoint(s).")

    def pick_encode_image(self):
        p = filedialog.askopenfilename(
            title="Choose input image",
            filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tif;*.tiff"), ("All files", "*.*")],
        )
        if p:
            path = Path(p)
            self.var_enc_image.set(str(path))
            self.var_enc_output.set(str(path.with_suffix(CONTAINER_EXT)))

    def pick_encode_ckpt(self):
        p = filedialog.askopenfilename(title="Choose checkpoint", filetypes=[("Checkpoint", "*.pth.tar"), ("All", "*.*")])
        if p:
            self.var_enc_ckpt.set(p)

    def pick_encode_output(self):
        p = filedialog.asksaveasfilename(
            title="Save .hpcm as",
            defaultextension=CONTAINER_EXT,
            filetypes=[("HPCM bitstream", "*.hpcm"), ("All files", "*.*")],
        )
        if p:
            self.var_enc_output.set(p)

    def pick_decode_hpcm(self):
        p = filedialog.askopenfilename(title="Choose .hpcm", filetypes=[("HPCM bitstream", "*.hpcm"), ("All files", "*.*")])
        if p:
            self.var_dec_hpcm.set(p)

    def pick_settings_ckpt(self):
        p = filedialog.askopenfilename(title="Choose default checkpoint", filetypes=[("Checkpoint", "*.pth.tar"), ("All", "*.*")])
        if p:
            self.var_set_ckpt.set(p)

    def encode_current(self):
        try:
            image_path = Path(self.var_enc_image.get()).expanduser().resolve()
            if not image_path.is_file():
                raise FileNotFoundError(f"Input image not found: {image_path}")
            ckpt = self.var_enc_ckpt.get().strip() or self.backend.default_checkpoint()
            if not ckpt:
                raise ValueError("No checkpoint selected and no default checkpoint available.")
            out_path = Path(self.var_enc_output.get().strip()).expanduser().resolve()
            if out_path.suffix.lower() != CONTAINER_EXT:
                out_path = out_path.with_suffix(CONTAINER_EXT)

            self.var_status.set("Encoding...")
            self.update_idletasks()
            stats = self.backend.encode_image(image_path, self.var_enc_model.get().strip(), ckpt, out_path)
            self.log("Encode complete:")
            for k, v in stats.items():
                self.log(f"  {k}: {v}")
            self.var_status.set(f"Saved: {out_path}")
            messagebox.showinfo(APP_NAME, f"Encoded successfully:\n{out_path}")
        except Exception as exc:
            self.show_error(APP_NAME, exc, "Encoding failed.")

    def _decode_common(self) -> Tuple[Image.Image, Dict[str, str], Path]:
        hpcm_path = Path(self.var_dec_hpcm.get().strip()).expanduser().resolve()
        if not hpcm_path.is_file():
            raise FileNotFoundError(f".hpcm file not found: {hpcm_path}")
        self.var_status.set("Decoding...")
        self.update_idletasks()
        img, stats = self.backend.decode_hpcm(hpcm_path)
        return img, stats, hpcm_path

    def decode_and_open_current(self):
        try:
            img, stats, hpcm_path = self._decode_common()
            tmp_dir = Path(tempfile.gettempdir()) / "HPCMToolDecoded"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            out_png = tmp_dir / f"{sanitize_filename(hpcm_path.stem)}_{int(time.time())}.png"
            img.save(out_png, format="PNG", optimize=True)
            os.startfile(str(out_png))
            self.log("Decode complete:")
            for k, v in stats.items():
                self.log(f"  {k}: {v}")
            self.log(f"  temp_png: {out_png}")
            self.var_status.set(f"Opened: {out_png.name}")
            messagebox.showinfo(APP_NAME, f"Decoded and opened:\n{out_png}")
        except Exception as exc:
            self.show_error(APP_NAME, exc, "Decoding failed.")

    def decode_and_save_current(self):
        try:
            img, stats, hpcm_path = self._decode_common()
            save_path = filedialog.asksaveasfilename(
                title="Save decoded PNG",
                defaultextension=".png",
                initialfile=f"{hpcm_path.stem}.png",
                filetypes=[("PNG", "*.png"), ("All files", "*.*")],
            )
            if not save_path:
                self.var_status.set("Decode canceled.")
                return
            out_png = Path(save_path).expanduser().resolve()
            out_png.parent.mkdir(parents=True, exist_ok=True)
            img.save(out_png, format="PNG", optimize=True)
            self.log("Decode complete (saved PNG):")
            for k, v in stats.items():
                self.log(f"  {k}: {v}")
            self.log(f"  saved_png: {out_png}")
            self.var_status.set(f"Saved decoded PNG: {out_png.name}")
            messagebox.showinfo(APP_NAME, f"Decoded PNG saved:\n{out_png}")
        except Exception as exc:
            self.show_error(APP_NAME, exc, "Decoding failed.")

    def import_checkpoint(self):
        try:
            p = filedialog.askopenfilename(title="Import checkpoint", filetypes=[("Checkpoint", "*.pth.tar"), ("All", "*.*")])
            if not p:
                return
            src = Path(p).expanduser().resolve()
            if not src.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {src}")
            dst_dir = user_checkpoint_dir()
            dst = dst_dir / src.name
            if dst.exists() and dst.resolve() != src:
                stem = src.name.replace(".pth.tar", "")
                dst = dst_dir / f"{stem}_{int(time.time())}.pth.tar"
            shutil.copy2(src, dst)
            self.var_set_ckpt.set(str(dst))
            self.refresh_checkpoint_lists()
            self.log(f"Imported checkpoint: {dst}")
            messagebox.showinfo(APP_NAME, f"Checkpoint imported:\n{dst}")
        except Exception as exc:
            self.show_error(APP_NAME, exc, "Checkpoint import failed.")

    def save_settings(self):
        try:
            data = {
                "default_model": self.var_set_model.get().strip(),
                "default_checkpoint": self.var_set_ckpt.get().strip(),
                "device_preference": self.var_set_device.get().strip(),
            }
            if data["default_model"] not in MODEL_CHOICES:
                raise ValueError(f"Invalid default model: {data['default_model']}")
            if data["device_preference"] not in {"auto", "cpu", "cuda"}:
                raise ValueError("Device preference must be one of: auto, cpu, cuda")
            if data["default_checkpoint"] and not Path(data["default_checkpoint"]).is_file():
                raise FileNotFoundError(f"Default checkpoint does not exist: {data['default_checkpoint']}")
            self.settings_store.save(data)
            self.backend.apply_settings(data)
            self.var_enc_model.set(data["default_model"])
            if data["default_checkpoint"]:
                self.var_enc_ckpt.set(data["default_checkpoint"])
            self.var_status.set(f"Settings saved. Device: {self.backend.device}")
            self.log("Settings saved.")
            messagebox.showinfo(APP_NAME, "Settings saved.")
        except Exception as exc:
            self.show_error(APP_NAME, exc, "Saving settings failed.")


def show_cli_error(message: str):
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(APP_NAME, message)
    root.destroy()


def decode_and_open_cli(backend: HPCMBackend, path: Path):
    try:
        img, _stats = backend.decode_hpcm(path)
        tmp_dir = Path(tempfile.gettempdir()) / "HPCMToolDecoded"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        out_png = tmp_dir / f"{sanitize_filename(path.stem)}_{int(time.time())}.png"
        img.save(out_png, format="PNG", optimize=True)
        os.startfile(str(out_png))
    except Exception as exc:
        show_cli_error(
            "Failed to decode .hpcm from Explorer open.\n\n"
            f"Error type: {type(exc).__name__}\n"
            f"Error detail: {exc}"
        )


def ensure_initial_default_settings(backend: HPCMBackend, store: SettingsStore):
    settings = store.load()
    changed = False

    if settings.get("default_model", "") not in MODEL_CHOICES:
        settings["default_model"] = "HPCM_Large"
        changed = True
    if settings.get("device_preference", "") not in {"auto", "cpu", "cuda"}:
        settings["device_preference"] = "auto"
        changed = True
    if not settings.get("default_checkpoint", ""):
        d = backend.default_checkpoint()
        if d:
            settings["default_checkpoint"] = d
            changed = True

    if changed:
        store.save(settings)
        backend.apply_settings(settings)


def main():
    store = SettingsStore(settings_path())
    backend = HPCMBackend(store)
    ensure_initial_default_settings(backend, store)

    if len(sys.argv) >= 2:
        arg_path = Path(sys.argv[1]).expanduser()
        if arg_path.exists():
            ext = arg_path.suffix.lower()
            if ext == CONTAINER_EXT:
                decode_and_open_cli(backend, arg_path.resolve())
                return
            if ext in IMAGE_EXTS:
                app = HPCMToolUI(backend, store, initial_image=arg_path.resolve())
                app.mainloop()
                return

    app = HPCMToolUI(backend, store)
    app.mainloop()


if __name__ == "__main__":
    main()
