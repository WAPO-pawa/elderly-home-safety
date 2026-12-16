"""
✅ 终极版：RK3399 Pro/RK3588 摄像头实时推理
✅ 支持：USB 摄像头 / MIPI 摄像头
✅ 按 q 键退出
✅ 解决：画框偏移、精度损失、烟火混淆
"""
import cv2
import numpy as np
import os
import sys

# ===================== 兼容导入 =====================
try:
    from rknnlite.api import RKNNLite as RKNN

    print("✅ 检测到开发板环境，使用 RKNNLite")
except ImportError:
    try:
        from rknn.api import RKNN

        print("✅ 检测到PC环境，使用 RKNN")
    except ImportError:
        print("❌ 错误：未安装 RKNN 或 RKNNLite！")
        sys.exit(1)

# ===================== 【配置区域】 =====================
RKNN_MODEL = "best_npu.rknn"  # 改成你的模型名
INPUT_SIZE = (320, 320)  # 必须和转换时一致
CLASS_NAMES = ["fire", "smoke", "fall"]  # 改成你的类别
CONF_THRESH = 0.4  # 置信度阈值
IOU_THRESH = 0.45
CAMERA_ID = 0  # 摄像头 ID（0 是默认摄像头，1 是第二个）


# ==========================================================

# ===================== 核心工具函数（和之前完全一致） =====================
def letterbox(img, input_size):
    h, w = img.shape[:2]
    scale = min(input_size[0] / w, input_size[1] / h)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = (input_size[0] - new_w) // 2
    pad_h = (input_size[1] - new_h) // 2
    img_padded = cv2.copyMakeBorder(
        img_resized, pad_h, input_size[1] - new_h - pad_h,
        pad_w, input_size[0] - new_w - pad_w,
        cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    return img_padded, (scale, pad_w, pad_h)


def non_max_suppression(boxes, scores, iou_thresh):
    if len(boxes) == 0:
        return []
    indices = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESH, iou_thresh)
    return [boxes[i] for i in indices.flatten()] if len(indices) > 0 else []


def get_color(class_name):
    if class_name == "fire":
        return (0, 0, 255)  # 红色 - 火焰
    elif class_name == "smoke":
        return (255, 165, 0)  # 橙色 - 烟雾
    else:
        return (0, 255, 0)  # 绿色 - 跌倒


# ===================== 实时检测器类 =====================
class RealTimeRKNNDetector:
    def __init__(self):
        print("\n" + "=" * 60)
        print("🔥 实时 RKNN 检测器初始化")
        print("=" * 60)

        # 1. 检查模型
        if not os.path.exists(RKNN_MODEL):
            raise FileNotFoundError(f"❌ 找不到模型：{RKNN_MODEL}")

        # 2. 加载模型
        print(f"\n[1/2] 加载模型...")
        self.rknn = RKNN()
        ret = self.rknn.load_rknn(RKNN_MODEL)
        if ret != 0:
            raise Exception(f"❌ 模型加载失败：{ret}")

        # 3. 初始化 NPU
        print(f"[2/2] 初始化 NPU...")
        if 'RKNNLite' in str(self.rknn.__class__):
            ret = self.rknn.init_runtime()
        else:
            ret = self.rknn.init_runtime(target='rk3399pro')

        if ret != 0:
            raise Exception(f"❌ NPU 初始化失败：{ret}")

        print("✅ 检测器初始化完成！")
        print("💡 提示：按 q 键退出")

    def detect_frame(self, img):
        """检测单帧图片（最终版：适配内置NMS输出）"""
        # 1. 预处理（保持不变）
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_input, (scale, pad_w, pad_h) = letterbox(img_rgb, INPUT_SIZE)
        img_input = np.expand_dims(img_input, axis=0)

        # 2. 推理（保持不变）
        outputs = self.rknn.inference(inputs=[img_input])
        
        all_results = []
        
        # 直接取索引5的输出，reshape成50个框×6个值
        dets = outputs[5].reshape(-1, 6)
        print(dets)

        for det in dets:
            conf = det[4]
            if conf < CONF_THRESH:
                continue

            # 提取坐标（内置NMS输出的是归一化的x1,y1,x2,y2）
            x1, y1, x2, y2 = det[:4]

            # 反算回原图坐标（注意：这里需要乘以输入尺寸320）
            x1 = x1 * INPUT_SIZE[0]
            y1 = y1 * INPUT_SIZE[1]
            x2 = x2 * INPUT_SIZE[0]
            y2 = y2 * INPUT_SIZE[1]

            # 减去padding并缩放回原图
            x1_ori = (x1 - pad_w) / scale
            y1_ori = (y1 - pad_h) / scale
            x2_ori = (x2 - pad_w) / scale
            y2_ori = (y2 - pad_h) / scale

            # 边界检查
            x1_ori, y1_ori = max(0, int(x1_ori)), max(0, int(y1_ori))
            x2_ori, y2_ori = min(img.shape[1], int(x2_ori)), min(img.shape[0], int(y2_ori))
            if x2_ori <= x1_ori or y2_ori <= y1_ori:
                continue

            class_id = int(det[5])
            # 防止类别越界
            if class_id >= len(CLASS_NAMES):
                continue

            all_results.append([
                x1_ori, y1_ori, x2_ori, y2_ori,
                conf, class_id, CLASS_NAMES[class_id]
            ])

        # 模型已经做过NMS，不需要二次处理
        return all_results

    def draw_results(self, img, results, fps):
        """在图片上画框和FPS"""
        img_result = img.copy()

        # 画检测结果
        for (x1, y1, x2, y2, conf, class_id, class_name) in results:
            color = get_color(class_name)
            label = f"{class_name} {conf:.2f}"

            cv2.rectangle(img_result, (x1, y1), (x2, y2), color, 2)
            cv2.rectangle(img_result, (x1, y1 - 25), (x1 + len(label) * 12, y1), color, -1)
            cv2.putText(img_result, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # 画 FPS
        fps_label = f"FPS: {fps:.1f}"
        cv2.putText(img_result, fps_label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        return img_result

    def run_camera(self):
        """运行摄像头实时检测"""
        print("\n🎥 正在打开摄像头...")
        cap = cv2.VideoCapture(CAMERA_ID)

        if not cap.isOpened():
            raise Exception(f"❌ 无法打开摄像头（ID: {CAMERA_ID}）")

        print(f"✅ 摄像头已打开！按 q 键退出")

        # 用于计算 FPS
        prev_time = 0
        fps = 0

        while True:
            # 1. 读取一帧
            ret, frame = cap.read()
            if not ret:
                print("❌ 无法读取摄像头画面")
                break

            # 2. 计算 FPS
            current_time = cv2.getTickCount()
            if prev_time > 0:
                fps = cv2.getTickFrequency() / (current_time - prev_time)
            prev_time = current_time

            # 3. 检测
            results = self.detect_frame(frame)

            # 4. 画结果
            frame_result = self.draw_results(frame, results, fps)

            # 5. 显示
            cv2.imshow("RKNN 实时检测", frame_result)

            # 6. 按 q 退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n👋 退出中...")
                break

        # 释放资源
        cap.release()
        cv2.destroyAllWindows()
        self.rknn.release()
        print("✅ 资源已释放")


# ===================== 运行 =====================
if __name__ == "__main__":
    try:
        detector = RealTimeRKNNDetector()
        img_path = "./testimg/02.jpg"
        a = detector.detect_frame(cv2.imread(img_path))
        print(a)
        detector.run_camera()
    except Exception as e:
        print(f"\n❌ 错误：{e}")
        import traceback

        traceback.print_exc()