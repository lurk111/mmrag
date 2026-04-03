import re


def normalize_query(query: str) -> str:
    query = (query or "").strip()
    query = re.sub(r"\s+", " ", query)
    return query


def build_query_variants(query: str) -> list[str]:
    q = normalize_query(query)
    variants = [q]

    def add(*items: str):
        for item in items:
            item = normalize_query(item)
            if item and item not in variants:
                variants.append(item)

    # 规格/参数/接口类
    if any(k in q for k in ["输入接口", "接口", "端口", "连接方式", "参数", "规格"]):
        add(
            "Input Ports HDMI USB-C interface ports",
            "产品接口 连接方式 HDMI USB-C",
            "规格 参数 输入接口",
            "default port",
            "port ports",
            "默认端口 端口 配置",
        )

    # 地点类
    if any(k in q for k in ["地点", "在哪里", "位置", "地址", "place", "location"]):
        add(
            "Place location address",
            "活动地点 位置 地址",
            "Place Nanjing",
        )

    # 时间类
    if any(k in q for k in ["时间", "日期", "什么时候", "发布日", "release date"]):
        add(
            "Date time release date",
            "活动时间 日期 发布时间",
        )

    # 音频问题
    if any(k in q for k in ["音频", "说", "提到", "讲了", "测试什么"]):
        add(
            "audio speech said testing",
            "speech recognition pipeline",
            "audio transcript content",
        )

    # 视频内容
    if any(k in q for k in ["视频", "画面", "展示", "演示", "关键帧"]):
        add(
            "video demonstration visual content",
            "视频画面 展示 演示",
            "video keyframe content",
        )

    # 技术文档 / 登录 / 配置 / 端口 / 账号密码
    if any(k in q.lower() for k in ["chirpstack", "登录", "账号", "密码", "配置", "网关", "服务器", "端口"]):
        add(
            "Chirpstack login server config port",
            "default port login account password",
            "账号 密码 登录 配置 默认端口",
            "server port web admin",
            "8080 admin password",
        )

    # 数字口径扩展
    if "8080" in q:
        add("port 8080", "default port 8080", "Chirpstack 8080")

    return variants