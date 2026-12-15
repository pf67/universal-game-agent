"""Compact always-on-top Tkinter UI for non-intrusive RPG human gameplay collection."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Sequence

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.collectors.rpg_play_collector import (  # noqa: E402
    DEFAULT_RPG_OUT_ROOT,
    DEFAULT_RPG_WATCH_ROOTS,
    SCENE_TAGS,
    CollectorStatus,
    RpgPlayCollectorController,
    export_human_rpg_to_atomic_jsonl,
)

DEFAULT_SETTINGS_PATH = Path(r"G:\AI\airi\tmp\game-data-flywheel\rpg_collector_settings.json")
DEFAULT_ATOMIC_EXPORT_DIR = Path(r"G:\AI\airi\tmp\game-data-flywheel\exports\human_rpg_atomic")


def load_collector_settings(settings_path: Path = DEFAULT_SETTINGS_PATH) -> dict[str, Any]:
    """Load persisted watch directories, output root, and GUI window preferences."""
    default_roots = [str(p) for p in DEFAULT_RPG_WATCH_ROOTS if p.exists()] or [str(DEFAULT_RPG_WATCH_ROOTS[0])]
    defaults: dict[str, Any] = {
        "watch_roots": default_roots,
        "out_root": str(DEFAULT_RPG_OUT_ROOT),
        "export_dir": str(DEFAULT_ATOMIC_EXPORT_DIR),
        "topmost": True,
        "min_screen_diff": 0.003,
        "max_events_per_episode": 200,
    }
    if not settings_path.is_file():
        return defaults
    try:
        loaded = json.loads(settings_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            roots = [str(x).strip() for x in (loaded.get("watch_roots") or []) if str(x).strip()]
            return {
                "watch_roots": roots or defaults["watch_roots"],
                "out_root": str(loaded.get("out_root") or defaults["out_root"]),
                "export_dir": str(loaded.get("export_dir") or defaults["export_dir"]),
                "topmost": bool(loaded.get("topmost", True)),
                "min_screen_diff": float(loaded.get("min_screen_diff", 0.003)),
                "max_events_per_episode": int(loaded.get("max_events_per_episode", 200)),
            }
    except Exception:  # noqa: BLE001
        pass
    return defaults


def save_collector_settings(settings: dict[str, Any], settings_path: Path = DEFAULT_SETTINGS_PATH) -> None:
    """Persist collector GUI settings cleanly via atomic replace."""
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = settings_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, settings_path)


def _format_disk_free_gib(target_path: Path) -> str:
    probe = target_path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(probe)
        return f"{usage.free / (1024**3):.1f} GiB"
    except OSError:
        return "未知"


def launch_rpg_collector_gui(
    *,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
    auto_start: bool = False,
) -> int:
    """Open the compact floating collector panel."""
    import tkinter as tk
    from tkinter import filedialog, messagebox

    cfg = load_collector_settings(settings_path)
    controller = RpgPlayCollectorController(
        watch_roots=cfg["watch_roots"],
        out_root=Path(cfg["out_root"]),
        max_events_per_episode=int(cfg["max_events_per_episode"]),
        min_screen_diff=float(cfg["min_screen_diff"]),
    )

    root = tk.Tk()
    root.title("AIRI RPG 人工采集助手")
    root.geometry("460x475")
    root.resizable(False, False)
    topmost_var = tk.BooleanVar(value=bool(cfg.get("topmost", True)))
    root.attributes("-topmost", topmost_var.get())

    state_var = tk.StringVar(value="未启动 — 点击「开始监听」后切回游戏即可")
    game_var = tk.StringVar(value="当前游戏: (未检测到受监控游戏窗口)")
    stats_var = tk.StringVar(value="本局: 0 | 累计有效步: 0 | 局数: 0 | 滤静帧: 0 | 已撤回: 0")
    action_var = tk.StringVar(value="最近动作: (暂无)")
    scene_var = tk.StringVar(value=f"场景标签 [F8]: {SCENE_TAGS[0]}")
    out_var = tk.StringVar(value=cfg["out_root"])
    disk_var = tk.StringVar(value=f"可用空间: {_format_disk_free_gib(Path(cfg['out_root']))}")

    bg_main = "#181a20"
    bg_card = "#22252e"
    fg_text = "#e8eaed"
    fg_muted = "#9aa0a6"
    root.configure(bg=bg_main)

    # Top status badge card
    card = tk.Frame(root, bg=bg_card, padx=12, pady=10, highlightbackground="#343844", highlightthickness=1)
    card.pack(fill="x", padx=12, pady=(10, 6))

    lbl_state = tk.Label(card, textvariable=state_var, bg=bg_card, fg="#8ab4f8", font=("Microsoft YaHei UI", 10, "bold"), anchor="w")
    lbl_state.pack(fill="x")
    tk.Label(card, textvariable=game_var, bg=bg_card, fg=fg_text, font=("Microsoft YaHei UI", 9), anchor="w").pack(fill="x", pady=(4, 0))
    tk.Label(card, textvariable=stats_var, bg=bg_card, fg="#81c995", font=("Microsoft YaHei UI", 9), anchor="w").pack(fill="x", pady=(3, 0))
    tk.Label(card, textvariable=action_var, bg=bg_card, fg=fg_muted, font=("Consolas", 9), anchor="w").pack(fill="x", pady=(3, 0))
    tk.Label(card, textvariable=scene_var, bg=bg_card, fg="#fdd663", font=("Microsoft YaHei UI", 9), anchor="w").pack(fill="x", pady=(3, 0))

    # Watch folders frame
    watch_frame = tk.LabelFrame(root, text="监控游戏根目录 (自动识别子目录中的游戏进程)", bg=bg_main, fg=fg_muted, font=("Microsoft YaHei UI", 9), padx=8, pady=6)
    watch_frame.pack(fill="x", padx=12, pady=4)

    lb_watch = tk.Listbox(watch_frame, height=3, bg=bg_card, fg=fg_text, selectbackground="#3c4043", relief="flat", font=("Consolas", 9))
    lb_watch.pack(side="left", fill="x", expand=True)
    for item in cfg["watch_roots"]:
        lb_watch.insert("end", item)

    btn_wcol = tk.Frame(watch_frame, bg=bg_main)
    btn_wcol.pack(side="right", padx=(6, 0))

    def _sync_settings_from_ui() -> None:
        roots_now = list(lb_watch.get(0, "end"))
        cfg["watch_roots"] = roots_now
        cfg["out_root"] = out_var.get().strip() or str(DEFAULT_RPG_OUT_ROOT)
        cfg["topmost"] = bool(topmost_var.get())
        save_collector_settings(cfg, settings_path)
        controller.set_config(watch_roots=roots_now, out_root=Path(cfg["out_root"]))
        disk_var.set(f"可用空间: {_format_disk_free_gib(Path(cfg['out_root']))}")

    def _add_watch_dir() -> None:
        chosen = filedialog.askdirectory(title="选择 RPG 游戏根目录 (例如 C:\\Games\\rpg)")
        if chosen and chosen not in lb_watch.get(0, "end"):
            lb_watch.insert("end", str(Path(chosen)))
            _sync_settings_from_ui()

    def _del_watch_dir() -> None:
        sel = list(lb_watch.curselection())
        for idx in reversed(sel):
            lb_watch.delete(idx)
        _sync_settings_from_ui()

    tk.Button(btn_wcol, text="+ 添加", width=7, command=_add_watch_dir, bg="#2d323e", fg=fg_text, relief="flat").pack(pady=1)
    tk.Button(btn_wcol, text="- 移除", width=7, command=_del_watch_dir, bg="#2d323e", fg=fg_text, relief="flat").pack(pady=1)

    # Output path frame
    out_frame = tk.LabelFrame(root, text="落盘路径 (严禁占用 C: 盘)", bg=bg_main, fg=fg_muted, font=("Microsoft YaHei UI", 9), padx=8, pady=6)
    out_frame.pack(fill="x", padx=12, pady=4)
    tk.Entry(out_frame, textvariable=out_var, bg=bg_card, fg=fg_text, relief="flat", font=("Consolas", 8)).pack(side="left", fill="x", expand=True)

    def _pick_out_dir() -> None:
        chosen = filedialog.askdirectory(title="选择采集输出目录 (推荐 G: 盘)")
        if chosen:
            out_var.set(str(Path(chosen)))
            _sync_settings_from_ui()

    tk.Button(out_frame, text="选择...", width=7, command=_pick_out_dir, bg="#2d323e", fg=fg_text, relief="flat").pack(side="right", padx=(6, 0))
    tk.Label(root, textvariable=disk_var, bg=bg_main, fg=fg_muted, font=("Microsoft YaHei UI", 8), anchor="e").pack(fill="x", padx=14)

    # Primary action buttons
    ctrl_row = tk.Frame(root, bg=bg_main)
    ctrl_row.pack(fill="x", padx=12, pady=(8, 4))

    btn_start = tk.Button(ctrl_row, text="开始监听", width=13, bg="#1a73e8", fg="#ffffff", font=("Microsoft YaHei UI", 9, "bold"), relief="flat", pady=5)
    btn_pause = tk.Button(ctrl_row, text="暂停 / 恢复 [F9]", width=16, bg="#3c4043", fg=fg_text, font=("Microsoft YaHei UI", 9), relief="flat", pady=5)
    btn_undo = tk.Button(ctrl_row, text="撤回15秒 [F10]", width=14, bg="#b06000", fg="#ffffff", font=("Microsoft YaHei UI", 9), relief="flat", pady=5)
    btn_start.pack(side="left", expand=True, padx=2)
    btn_pause.pack(side="left", expand=True, padx=2)
    btn_undo.pack(side="left", expand=True, padx=2)

    ctrl_row2 = tk.Frame(root, bg=bg_main)
    ctrl_row2.pack(fill="x", padx=12, pady=4)
    btn_scene = tk.Button(ctrl_row2, text="切换场景 [F8]", width=13, bg="#2d323e", fg=fg_text, font=("Microsoft YaHei UI", 9), relief="flat", pady=4)
    btn_export = tk.Button(ctrl_row2, text="导出纯原子训练集", width=18, bg="#137333", fg="#ffffff", font=("Microsoft YaHei UI", 9, "bold"), relief="flat", pady=4)
    btn_open = tk.Button(ctrl_row2, text="打开采集目录", width=12, bg="#2d323e", fg=fg_text, font=("Microsoft YaHei UI", 9), relief="flat", pady=4)
    btn_scene.pack(side="left", expand=True, padx=2)
    btn_export.pack(side="left", expand=True, padx=2)
    btn_open.pack(side="left", expand=True, padx=2)

    footer = tk.Frame(root, bg=bg_main)
    footer.pack(fill="x", padx=12, pady=(4, 8))

    def _toggle_topmost() -> None:
        root.attributes("-topmost", bool(topmost_var.get()))
        _sync_settings_from_ui()

    tk.Checkbutton(
        footer,
        text="窗口置顶 (随时查看状态)",
        variable=topmost_var,
        command=_toggle_topmost,
        bg=bg_main,
        fg=fg_muted,
        selectcolor=bg_card,
        activebackground=bg_main,
        font=("Microsoft YaHei UI", 8),
    ).pack(side="left")
    tk.Label(footer, text="热键: F8 切标签 | F9 暂停/跳过敏感 | F10 撤回15秒", bg=bg_main, fg=fg_muted, font=("Microsoft YaHei UI", 8)).pack(side="right")

    is_running = {"val": False}

    def _on_toggle_start() -> None:
        _sync_settings_from_ui()
        if not is_running["val"]:
            controller.start()
            is_running["val"] = True
            btn_start.configure(text="停止监听", bg="#c5221f")
        else:
            controller.stop()
            is_running["val"] = False
            btn_start.configure(text="开始监听", bg="#1a73e8")

    def _on_toggle_pause() -> None:
        if is_running["val"]:
            controller.toggle_pause()

    def _on_undo() -> None:
        if is_running["val"]:
            controller.request_discard_recent(15.0)

    def _on_scene() -> None:
        tag = controller.cycle_scene_tag()
        scene_var.set(f"场景标签 [F8]: {tag}")

    def _on_export() -> None:
        raw_r = Path(out_var.get().strip() or str(DEFAULT_RPG_OUT_ROOT))
        exp_r = Path(cfg.get("export_dir") or str(DEFAULT_ATOMIC_EXPORT_DIR))
        btn_export.configure(state="disabled", text="正在导出...")

        def _worker() -> None:
            try:
                man = export_human_rpg_to_atomic_jsonl(raw_root=raw_r, export_dir=exp_r)
                msg = (
                    f"导出完成！\n"
                    f"有效样本: {man['total_valid']} (Train {man['train_count']} / Val {man['val_count']})\n"
                    f"动作分布: {json.dumps(man['op_counts'], ensure_ascii=False)}\n"
                    f"输出目录: {man['export_dir']}"
                )
                root.after(0, lambda: messagebox.showinfo("导出成功", msg))
            except Exception as exc:  # noqa: BLE001
                err_txt = f"{type(exc).__name__}: {exc}"
                root.after(0, lambda: messagebox.showerror("导出失败", err_txt))
            finally:
                root.after(0, lambda: btn_export.configure(state="normal", text="导出纯原子训练集"))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_open_dir() -> None:
        p = Path(out_var.get().strip() or str(DEFAULT_RPG_OUT_ROOT))
        p.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(p))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(p)])

    btn_start.configure(command=_on_toggle_start)
    btn_pause.configure(command=_on_toggle_pause)
    btn_undo.configure(command=_on_undo)
    btn_scene.configure(command=_on_scene)
    btn_export.configure(command=_on_export)
    btn_open.configure(command=_on_open_dir)

    state_label_map = {
        "idle": ("未启动 — 点击「开始监听」后切回游戏即可", "#9aa0a6"),
        "standby": ("等待游戏窗口 — 请切到 C:\\Games\\rpg 中的游戏", "#fdd663"),
        "recording": ("● 正在自动采集 (按 F9 暂停 / F10 撤回15秒)", "#81c995"),
        "paused": ("‖ 已暂停采集 (按 F9 恢复，敏感片段不会录盘)", "#f28b82"),
    }

    def _refresh_loop() -> None:
        st: CollectorStatus = controller.get_status()
        txt, col = state_label_map.get(st.state, (st.state, fg_text))
        if st.last_error:
            txt = f"错误: {st.last_error[:60]}"
            col = "#f28b82"
        state_var.set(txt)
        lbl_state.configure(fg=col)
        if st.current_game_id:
            game_var.set(f"当前游戏: {st.current_game_id}  [{st.current_engine}]")
        else:
            game_var.set("当前游戏: (未检测到受监控游戏窗口)")
        stats_var.set(
            f"本局: {st.episode_events} | 累计有效步: {st.total_events} | 局数: {st.total_episodes} "
            f"| 滤静帧: {st.dropped_zero_diff + st.dropped_dialogue_spam} | 已撤回: {st.discarded_events}"
        )
        action_var.set(f"最近动作: {st.last_action or '(暂无)'}")
        scene_var.set(f"场景标签 [F8]: {st.scene_tag}")
        root.after(250, _refresh_loop)

    def _on_close() -> None:
        _sync_settings_from_ui()
        if is_running["val"]:
            controller.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    if auto_start:
        root.after(100, _on_toggle_start)
    root.after(200, _refresh_loop)
    root.mainloop()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AIRI RPG Human Play Collector Floating GUI")
    p.add_argument("--settings", default=str(DEFAULT_SETTINGS_PATH), help="Persisted GUI settings JSON")
    p.add_argument("--auto-start", action="store_true", help="Automatically start watching on launch")
    p.add_argument("--smoke-check", action="store_true", help="Validate imports, settings & controller without opening GUI")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    spath = Path(args.settings)
    if args.smoke_check:
        cfg = load_collector_settings(spath)
        ctrl = RpgPlayCollectorController(
            watch_roots=cfg["watch_roots"],
            out_root=Path(cfg["out_root"]),
            max_events_per_episode=int(cfg["max_events_per_episode"]),
            min_screen_diff=float(cfg["min_screen_diff"]),
        )
        st = ctrl.get_status()
        print(json.dumps({"smoke_ok": True, "state": st.state, "watched_roots": st.watched_roots, "out_root": st.out_root}, ensure_ascii=False))
        return 0
    return launch_rpg_collector_gui(settings_path=spath, auto_start=args.auto_start)


if __name__ == "__main__":
    raise SystemExit(main())
