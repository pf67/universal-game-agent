# Gemini / Codex 双引擎入口

启动或热切换时先读 `.agent-ops/CONTRACT.md` 和 `.agent-ops/BOARD.md`。按本机配置读取仓库外的 `ops/HANDOFF.md`，核对控制者、epoch、任务和工作树归属。私有记录不得回填到仓库。

在 Windows PowerShell 5.1 中设置 `UGA_RUNTIME_ROOT` 和 `UGA_WAL_ROOT`，运行 `.\scripts\agent-ops\status.ps1`。核对分支、HEAD、未提交改动、独占锁、租约和 WAL。异常时保留现场，向主控报告。

仅在获准交接后运行同目录下的 `takeover.ps1 -Owner Astra` 或 `-Owner Gemini`，复查 epoch 与控制者。交接不转移工作树或实机权限。仅在获分配的树内修改和提交，回报 SHA、验收命令及遗留风险。
