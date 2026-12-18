# Pico 4 Ultra 仿真示教

Pico 4 Ultra 通过 PICO Browser 的 WebXR immersive-vr 控制器接口连接键盘示教采集器。头显无需进入服务器容器网段。电脑和头显连接同一局域网，电脑通过 SSH 隧道访问 fyp，再把 HTTPS 控制页转给头显。

先在第一个本机终端启动 fyp 上的仿真采集服务（这个终端保持运行）：

```bash
cd /Users/sheldon/FYP/kitchen_benchmark
bash scripts/keyboard_collect.sh
```

再在第二个本机终端启动 Pico HTTPS 页面：

```bash
cd /Users/sheldon/FYP/kitchen_benchmark
bash scripts/pico_collect_local.sh
```

第二个脚本会复用第一个脚本建立的 SSH 隧道，不会重复占用 8767 端口。

终端会打印本机局域网地址。Pico Browser 打开 `https://<本机IP>:8768/pico`。首次访问需确认临时自签名证书提示。点击“开始新一轮”，然后点“进入 VR 并连接手柄”。建议先用 B1 慢速试抓。回合结束可在页面看 benchmark 报告。

右手摇杆控制底盘，左手摇杆控制当前活动臂末端。左扳机渐进夹紧，左握把渐进张开。按左摇杆切换左右臂。右扳机慢速，右握把小幅旋转手腕。XR 会话结束时自动暂停。WebXR 只在安全上下文可用，因此通过 HTTPS 提供页面。

`pico_collect.sh` 是 fyp 端直接服务的备选方式。fyp 位于容器网络时，打印出的容器 IP 可能无法从头显路由，此时使用上面的本机代理脚本。

PICO 官方资料说明其浏览器运行时支持 WebXR 和控制器交互。[PICO WebXR 文档](https://developer.picoxr.com/document/web/) `XRInputSource.gamepad` 属于安全上下文接口。[WebXR Gamepad 接口](https://developer.mozilla.org/en-US/docs/Web/API/XRInputSource/gamepad)

当前环境没有 Pico 4 Ultra 本体。控制页、HTTPS 服务、输入路由和保存评分接口均可在无头显环境检查，但控制器实际轴号和头显证书交互仍需你戴上设备做首次试抓。
