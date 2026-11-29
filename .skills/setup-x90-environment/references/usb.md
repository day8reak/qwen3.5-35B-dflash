# USB HDC 在 WSL2 上的连接与恢复

1. 在 Windows 运行 `usbipd list`。从 WSL 也可运行 `usbipd.exe list`。`Connected` 才是当前枚举结果。`Persisted` 中的 HDC 条目只记录历史绑定。当前列表没有目标时，确认设备接在这台 Windows 主机上，检查数据线、接口、设备 USB 调试和授权弹窗。
2. 对照当前 VID/PID、描述、BUSID 选中设备。实测 CPro 暴露为 `12d1:5000 HDC Device`，BUSID 可能变化。若显示 `Not shared`，在管理员 PowerShell 中运行 `usbipd bind --busid <BUSID>`。只有 usbipd 明确报告 USBPcap 等过滤驱动需要强制绑定时，才对这只设备加 `--force`。接着运行 `usbipd attach --wsl --busid <BUSID>`。重插后重新确认当前行与状态。
3. 在 WSL 运行 `lsusb`、`ls -l /dev/bus/usb/<BUS>/<DEV>`。如果当前 HDC 用户不能读写节点且日志出现 `libusb ... errno=13`，仅为确认过的当前节点授予访问权限。有 ACL 时可用 `sudo setfacl -m "u:$(id -un):rw" "$USB_NODE"`；本次使用 `sudo chgrp "$(id -gn)" "$USB_NODE" && sudo chmod g+rw "$USB_NODE"`。可用已授权的 WSL root 会话执行同样操作。重插会生成新的设备节点，需重新确认编号和权限。
4. 再运行 `hdc list targets -v`。本次 HDC server 在 USB 权限修复前已经启动，重新启动本次专用的 server（`hdc start -r`）后完成枚举。共享 server 上若有其他会话，先协调，或使用独立本地端口。选择返回的序列号，等待设备端授权，最后确认 `hdc -t "$SN" shell 'echo SHELL_READY; param get ohos.boot.chiptype'` 的实际输出。

在原生 Linux 上，从 `lsusb`、设备权限和 HDC 枚举开始。HDC 运行在 Windows 时也可以使用 Windows 客户端访问同一只设备，按正在使用的宿主选择 USB 归属。
