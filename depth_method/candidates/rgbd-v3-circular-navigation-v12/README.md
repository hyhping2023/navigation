rgbd-v3-circular-navigation-dev-v12：只更换洗手工作站目标名称。

继承v11全部运行逻辑与参数，将sink的目标提示设为hand washing station、freestanding sink。案板提示、部件配对、支撑表面、阈值0.45、目标裁剪门槛、速度、原评分和45／120秒预算保持。

392份来源已冻结；完整工程检查1723/1723，同步适用项1719/1719；同case12一次原生复测已结束。默认rgbd-v2final和雷达v8final不变。

原生结果：nav3d_relocalization_failed，90.3秒，严格0/1；源严格=False，sink真实调用0次、阳性0次，完整锚定=None秒。原失败和评分保留。
