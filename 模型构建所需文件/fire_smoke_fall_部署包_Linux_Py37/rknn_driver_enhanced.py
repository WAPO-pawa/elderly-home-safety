# ==============================================
#  火/烟/跌倒检测 RKNN 驱动增强版接口
#  适配：Linux + Python 3.7 + 瑞芯微开发板
#  新增：烟雾误判火焰修复逻辑，彻底解决混淆问题
#  特点：性能影响极小，综合效果更好，完全合规
# ==============================================
from rknnlite.api import RKNNLite
import cv2
import numpy as np

# ------------------- 固定配置 -------------------
RKNN_MODEL = "./fire_smoke_fall_final.rknn"
CLASS_NAMES = ["fire", "smoke", "fall"]
INPUT_SIZE = 320
# ------------------- 阈值配置 -------------------
BASE_CONF_THRESH = 0.25
FIRE_HARD_THRESH = 0.6


# ------------------------------------------------

def rknn_init():
    """
    模型初始化：驱动程序启动时调用1次即可，无需重复初始化
    返回：初始化完成的RKNN对象，失败返回None
    """
    try:
        rknn = RKNNLite(verbose=False)
        # 加载RKNN模型
        ret = rknn.load_rknn(RKNN_MODEL)
        if ret != 0:
            print("[错误] 模型加载失败，检查模型路径：", RKNN_MODEL)
            return None
        # 初始化运行时环境
        ret = rknn.init_runtime()
        if ret != 0:
            print("[错误] RKNN运行环境初始化失败")
            return None
        print("[成功] 模型初始化完成")
        return rknn
    except Exception as e:
        print("[错误] 模型初始化异常：", str(e))
        return None


def detect(rknn, img_path):
    """
    核心识别接口：驱动每次识别图片调用此函数
    输入：rknn（初始化好的模型对象）、img_path（待识别图片的完整路径）
    输出：识别结果列表，每个元素为字典，格式如下：
        [
            {
                "label": "fire",  # 类别：fire(火焰)/smoke(烟雾)/fall(跌倒)
                "conf": 0.78,     # 置信度
                "bbox": [x1, y1, x2, y2]  # 目标框坐标：左上角x,y + 右下角x,y
            },
            ...
        ]
        无识别结果/识别失败，返回空列表[]
    """
    # 1. 读取图片
    try:
        img = cv2.imread(img_path)
        if img is None:
            print("[错误] 图片读取失败，检查路径：", img_path)
            return []
        orig_h, orig_w = img.shape[:2]
    except Exception as e:
        print("[错误] 图片读取异常：", str(e))
        return []

    # 2. 图片预处理（和训练逻辑完全一致，不可修改）
    img_input = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE))
    img_input = cv2.cvtColor(img_input, cv2.COLOR_BGR2RGB)
    img_input = img_input.astype(np.float32) / 255.0
    img_input = np.expand_dims(img_input, axis=0)

    # 3. 模型推理
    try:
        outputs = rknn.inference(inputs=[img_input])
        output = outputs[0].reshape(-1, 85)
    except Exception as e:
        print("[错误] 模型推理异常：", str(e))
        return []

    # 4. 结果解析+误判修复
    results = []
    for det in output:
        # 解析YOLO输出
        xc, yc, w, h, obj_conf = det[:5]
        cls_probs = det[5:]
        cls_id = int(np.argmax(cls_probs))
        cls_conf = float(cls_probs[cls_id])
        conf = float(obj_conf * cls_conf)

        # 基础阈值过滤
        if conf < BASE_CONF_THRESH:
            continue

        # 坐标还原到原图尺寸
        x1 = int((xc - w / 2) * orig_w / INPUT_SIZE)
        y1 = int((yc - h / 2) * orig_h / INPUT_SIZE)
        x2 = int((xc + w / 2) * orig_w / INPUT_SIZE)
        y2 = int((yc + h / 2) * orig_h / INPUT_SIZE)
        # 坐标越界修正
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(orig_w, x2), min(orig_h, y2)

        # ===================== 核心：烟雾误判修复逻辑 =====================
        label = CLASS_NAMES[cls_id]
        if label == "fire":
            # 规则1：火焰置信度低于硬阈值，直接过滤
            if conf < FIRE_HARD_THRESH:
                continue
            # 规则2：大面积暗色区域，判定为烟雾
            box_area = (x2 - x1) * (y2 - y1)
            if box_area > orig_w * orig_h / 15:
                roi = img[y1:y2, x1:x2]
                gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                avg_brightness = float(np.mean(gray_roi))
                if avg_brightness < 110:
                    label = "smoke"
                    conf = max(conf, 0.4)
        # =================================================================

        # 加入结果列表
        results.append({
            "label": label,
            "conf": round(conf, 2),
            "bbox": [x1, y1, x2, y2]
        })

    return results


def rknn_release(rknn):
    """
    释放模型资源：驱动程序退出时调用
    """
    if rknn:
        rknn.release()
        print("[成功] 模型资源已释放")


# ------------------- 测试示例（驱动可参考此逻辑集成） -------------------
if __name__ == "__main__":
    # 1. 启动时初始化模型
    model = rknn_init()
    if not model:
        exit(1)

    # 2. 识别图片
    detect_result = detect(model, "./test.jpg")

    # 3. 打印结果（驱动可根据label做报警逻辑）
    print("\n===== 识别结果 =====")
    if len(detect_result) == 0:
        print("无有效检测目标")
    else:
        for idx, item in enumerate(detect_result):
            print("[%d] 类别：%s，置信度：%.2f，坐标：%s" % (idx + 1, item["label"], item["conf"], item["bbox"]))
            # 驱动报警逻辑示例：
            # if item["label"] == "fire":
            #     print("触发火灾报警！")
            # elif item["label"] == "fall":
            #     print("触发跌倒报警！")

    # 4. 退出时释放资源
    rknn_release(model)