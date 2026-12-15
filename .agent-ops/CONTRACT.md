# 双引擎共享契约

- 保持 I2=0。核心和驱动禁止写入单款游戏的攻略、实体名或补丁。零样本基准 `staffer_case`、`touhou_monster_td`、`sky_and_earth` 禁入训练、蒸馏及衍生数据。
- 前台零抢夺。禁止切焦点、移动系统光标或注入前台键鼠。用户存档只经隔离驱动操作。保留 WAL、备份和隔离区，由原驱动恢复并逐字节验证。禁止清锁、删日志或强杀进程。
- 两引擎设置相同的外部共享目录 `-RuntimeRoot` 和实际桌面隔离目录 `-WalRoot`（工作目录旁的 `.airi-isolation-wal` 或显式配置），也可用入口中的环境变量。均须为已存在的本机绝对路径。只查该 WAL 根的 `ini-*`、`dir-*` 槽。未纳管任务须人工确认已退出。
- `ops/HANDOFF.md` 使用 UTF-8。头部逐行记录正整数 `epoch`、`updated_at_utc`、`controller`、`upstream`（路径和括号内的分支 @ 短 SHA）。`## Worktrees & Exclusive Ownership` 下按 ``- `路径` (`分支`) -> Owner: Astra (CPU)`` 登记。控制者与工作树负责人独立。
- `status.ps1` 输出只读 JSON。非零时暂停切换并核查原因。获准后用 `takeover.ps1 -Owner Gemini -ExpectedEpoch 现值`。所有写者共用 `locks/real-run.lock`，禁止并行手改交接文件。
- 仅授权 GPU 或 real-run 工作树可用 `run-exclusive.ps1 -Owner Astra -ScriptPath 脚本路径`。`-ScriptArgs` 传位置参数。只传同步 PowerShell 任务，不得派生脱管进程。独立进程持锁，每两秒更新 `real-run.lease.json`。心跳超时仅告警。只有获得系统锁并确认原 PID 已消失或启动时间不同，才能替换遗留租约。
- 离线自测执行 `.\scripts\agent-ops\test-offline.ps1`。路径、密钥、租约、快照、权重和会话信息留在本机。
