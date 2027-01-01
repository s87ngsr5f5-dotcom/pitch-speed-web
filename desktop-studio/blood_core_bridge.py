#!/usr/bin/env python3
"""
Blood (`pitch-core/`) 核心测速引擎 Python 桥接层。

加载优先级：
1. 原生 C ABI 动态库（`libpitch_core.so` / `pitch_core.dylib` / `pitch_core.dll`，零开销 ctypes 直调）；
2. 跨平台 Blood WebAssembly 产物（`public/wasm/pitch_core.wasm`，经 `wasmtime` 执行与 Web PWA 逐字节相同的 Blood 引擎）；
3. 若本机既无原生动态库也未安装 `wasmtime`，返回 None 由调用方优雅回退纯 Python 实现。
"""

from __future__ import annotations

import ctypes
import os
import struct
from pathlib import Path
from typing import Optional, Sequence, Tuple

BLOOD_CORE_MAGIC = 0x5043_0001
_STUDIO_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _STUDIO_DIR.parent


class _NativeBloodCore:
    """基于 ctypes 的 Blood 原生动态库后端（cdylib）。"""

    backend_name = "native-cdylib"

    def __init__(self, lib_path: Path) -> None:
        lib = ctypes.CDLL(str(lib_path))
        lib.pc_root.argtypes = [ctypes.c_uint32]
        lib.pc_root.restype = ctypes.c_uint32
        magic = int(lib.pc_root(0))
        if magic != BLOOD_CORE_MAGIC:
            raise RuntimeError(f"Blood native magic mismatch: 0x{magic:08x}")

        lib.pc_equivalent_ball_diameter.argtypes = [ctypes.c_double, ctypes.c_double]
        lib.pc_equivalent_ball_diameter.restype = ctypes.c_double

        lib.pc_is_flight_corridor_ball.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_uint32, ctypes.c_double,
        ]
        lib.pc_is_flight_corridor_ball.restype = ctypes.c_uint32

        lib.pc_fit_quadratic_residual.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
        ]
        lib.pc_fit_quadratic_residual.restype = ctypes.c_uint32

        lib.pc_has_approaching_perspective.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
        ]
        lib.pc_has_approaching_perspective.restype = ctypes.c_uint32

        lib.pc_is_camera_steady.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.pc_is_camera_steady.restype = ctypes.c_uint32

        self._lib = lib
        self.artifact_path = str(lib_path)

    def equivalent_ball_diameter(self, width: float, height: float) -> float:
        return float(self._lib.pc_equivalent_ball_diameter(float(width), float(height)))

    def is_flight_corridor_ball(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        video_width: float,
        video_height: float,
        has_region: bool = False,
        max_aspect: float = 4.5,
    ) -> bool:
        return bool(
            self._lib.pc_is_flight_corridor_ball(
                float(x), float(y), float(width), float(height),
                float(video_width), float(video_height),
                1 if has_region else 0, float(max_aspect),
            )
        )

    def fit_quadratic_residual(
        self, xs: Sequence[float], ys: Sequence[float], ts: Sequence[float]
    ) -> Tuple[float, float, float]:
        n = len(xs)
        if n < 4 or len(ys) != n or len(ts) != n:
            return 999.0, 999.0, 0.0
        arr_t = ctypes.c_double * n
        cx = arr_t(*xs)
        cy = arr_t(*ys)
        ct = arr_t(*ts)
        out = (ctypes.c_double * 3)()
        ok = self._lib.pc_fit_quadratic_residual(cx, n, cy, n, ct, n, out, 3)
        if not ok:
            return 999.0, 999.0, 0.0
        return float(out[0]), float(out[1]), float(out[2])

    def has_approaching_perspective(
        self, xs: Sequence[float], ys: Sequence[float], ts: Sequence[float], sizes: Sequence[float]
    ) -> bool:
        n = len(xs)
        if n < 6 or len(ys) != n or len(ts) != n or len(sizes) != n:
            return False
        arr_t = ctypes.c_double * n
        return bool(
            self._lib.pc_has_approaching_perspective(
                arr_t(*xs), n, arr_t(*ys), n, arr_t(*ts), n, arr_t(*sizes), n
            )
        )

    def is_camera_steady(
        self, prev_bytes: bytes, curr_bytes: bytes, next_bytes: bytes, width: int, height: int, relaxed: bool = False
    ) -> bool:
        n = len(prev_bytes)
        buf_t = ctypes.c_uint8 * n
        return bool(
            self._lib.pc_is_camera_steady(
                buf_t.from_buffer_copy(prev_bytes), n,
                buf_t.from_buffer_copy(curr_bytes), n,
                buf_t.from_buffer_copy(next_bytes), n,
                int(width), int(height), 1 if relaxed else 0,
            )
        )


class _WasmBloodCore:
    """基于 wasmtime 的跨平台 Blood WebAssembly 后端（与 Web PWA 共享同一份 pitch_core.wasm）。"""

    backend_name = "wasmtime"

    def __init__(self, wasm_path: Path) -> None:
        import wasmtime

        engine = wasmtime.Engine()
        module = wasmtime.Module.from_file(engine, str(wasm_path))
        store = wasmtime.Store(engine)
        instance = wasmtime.Instance(store, module, [])
        exports = instance.exports(store)

        if "__wasm_call_ctors" in exports:
            exports["__wasm_call_ctors"](store)
        magic = int(exports["pc_root"](store, 0)) & 0xFFFFFFFF
        if magic != BLOOD_CORE_MAGIC:
            raise RuntimeError(f"Blood wasm magic mismatch: 0x{magic:08x}")

        self._store = store
        self._ex = exports
        self._mem = exports["memory"]
        self._slots: dict[str, Tuple[int, int]] = {}
        self.artifact_path = str(wasm_path)

    def _ensure_slot(self, key: str, needed: int, align: int = 8) -> int:
        req = max(16, needed)
        cur = self._slots.get(key)
        if cur is not None and cur[1] >= req:
            return cur[0]
        if cur is not None:
            self._ex["blood_free"](self._store, cur[0], cur[1])
        alloc_size = max(64, req)
        ptr = int(self._ex["blood_alloc"](self._store, alloc_size, align)) & 0xFFFFFFFF
        if ptr == 0:
            raise MemoryError(f"Blood Wasm blood_alloc({alloc_size}) failed")
        self._slots[key] = (ptr, alloc_size)
        return ptr

    def _write_f64(self, key: str, vals: Sequence[float]) -> int:
        raw = struct.pack(f"<{len(vals)}d", *vals)
        ptr = self._ensure_slot(key, len(raw), 8)
        self._mem.write(self._store, raw, ptr)
        return ptr

    def _write_u8(self, key: str, raw: bytes) -> int:
        ptr = self._ensure_slot(key, len(raw), 16)
        self._mem.write(self._store, raw, ptr)
        return ptr

    def equivalent_ball_diameter(self, width: float, height: float) -> float:
        return float(self._ex["pc_equivalent_ball_diameter"](self._store, float(width), float(height)))

    def is_flight_corridor_ball(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        video_width: float,
        video_height: float,
        has_region: bool = False,
        max_aspect: float = 4.5,
    ) -> bool:
        return bool(
            self._ex["pc_is_flight_corridor_ball"](
                self._store,
                float(x), float(y), float(width), float(height),
                float(video_width), float(video_height),
                1 if has_region else 0, float(max_aspect),
            )
        )

    def fit_quadratic_residual(
        self, xs: Sequence[float], ys: Sequence[float], ts: Sequence[float]
    ) -> Tuple[float, float, float]:
        n = len(xs)
        if n < 4 or len(ys) != n or len(ts) != n:
            return 999.0, 999.0, 0.0
        px = self._write_f64("fx", xs)
        py = self._write_f64("fy", ys)
        pt = self._write_f64("ft", ts)
        pout = self._ensure_slot("out", 24, 8)
        ok = self._ex["pc_fit_quadratic_residual"](self._store, px, n, py, n, pt, n, pout, 3)
        if not ok:
            return 999.0, 999.0, 0.0
        raw = bytes(self._mem.read(self._store, pout, pout + 24))
        return struct.unpack("<3d", raw)

    def has_approaching_perspective(
        self, xs: Sequence[float], ys: Sequence[float], ts: Sequence[float], sizes: Sequence[float]
    ) -> bool:
        n = len(xs)
        if n < 6 or len(ys) != n or len(ts) != n or len(sizes) != n:
            return False
        px = self._write_f64("ax", xs)
        py = self._write_f64("ay", ys)
        pt = self._write_f64("at", ts)
        ps = self._write_f64("as", sizes)
        return bool(
            self._ex["pc_has_approaching_perspective"](self._store, px, n, py, n, pt, n, ps, n)
        )

    def is_camera_steady(
        self, prev_bytes: bytes, curr_bytes: bytes, next_bytes: bytes, width: int, height: int, relaxed: bool = False
    ) -> bool:
        n = len(prev_bytes)
        p0 = self._write_u8("u0", prev_bytes)
        p1 = self._write_u8("u1", curr_bytes)
        p2 = self._write_u8("u2", next_bytes)
        return bool(
            self._ex["pc_is_camera_steady"](
                self._store, p0, n, p1, n, p2, n, int(width), int(height), 1 if relaxed else 0
            )
        )


_CACHED_CORE: Optional[object] = None
_INITIALIZED = False


def get_blood_core() -> Optional[object]:
    """获取当前可用的 Blood 核心运行时单例（优先原生 cdylib，次选 wasmtime Wasm）。"""
    global _CACHED_CORE, _INITIALIZED
    if _INITIALIZED:
        return _CACHED_CORE
    _INITIALIZED = True

    if os.environ.get("SMARTSCOUT_DISABLE_BLOOD_CORE") == "1":
        return None

    for name in ("libpitch_core.so", "pitch_core.dylib", "pitch_core.dll"):
        cand = _STUDIO_DIR / name
        if cand.is_file():
            try:
                _CACHED_CORE = _NativeBloodCore(cand)
                return _CACHED_CORE
            except Exception:
                pass

    wasm_cand = _REPO_ROOT / "public" / "wasm" / "pitch_core.wasm"
    if wasm_cand.is_file():
        try:
            _CACHED_CORE = _WasmBloodCore(wasm_cand)
            return _CACHED_CORE
        except Exception:
            pass

    return None
