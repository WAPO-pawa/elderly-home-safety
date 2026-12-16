import cv2
import threading
import time
import numpy as np
from typing import Tuple, List, Dict, Optional
from evdev import InputDevice, ecodes
from module import camera_control, bone_detection
from model.rknn_detection4 import RKNNInferenceModel, ImageProcessor
import fall_fire_detection
from fan_light import Human_detection, Light_automatic

# ===================== 固定参数 =====================
SCREEN_W = 1920    # 屏幕宽
SCREEN_H = 1080    # 屏幕高
VIDEO_W = 1520     # 视频区宽度
TOUCH_DEV = "/dev/input/event4"  # 触控设备

CONF_THRESHOLD = 0.3
NMS_THRESHOLD = 0.5
CLASS_NAMES = ["fire", "smoke", "fall"]
# 触控坐标
touch_lock = threading.Lock()
raw_x, raw_y = -1, -1
device_thread = None
fan_d = None
lig_a = None
# bon_d = None
result = None

# ===================== 触摸读取 =====================
def touch_listener():
    global raw_x, raw_y
    dev = InputDevice(TOUCH_DEV)
    x, y = 0, 0
    # 你的触控屏最大值
    MAX_X = 2048
    MAX_Y = 1400
    
    for event in dev.read_loop():
        with touch_lock:
            if event.type == ecodes.EV_ABS:
                if event.code == ecodes.ABS_MT_POSITION_X:
                    x = event.value
                elif event.code == ecodes.ABS_MT_POSITION_Y:
                    y = event.value
                # 触摸按下时记录坐标
                elif event.code == ecodes.ABS_MT_TRACKING_ID :
                    if event.value != -1:
                        raw_x = int(x * 1920 / MAX_X)
                        raw_y = int(y * 1080 / MAX_Y)
                    else:
                        raw_x = -1
                        raw_y = -1

# ===================== 按钮判断 =====================
def check_click():
    global raw_x, raw_y, device_thread
    global fan_d, lig_a, bon_d
    if fan_d == None:
        fan_d = Human_detection()
    if lig_a == None:
        lig_a = Light_automatic()
    # if bon_d == None:
    #     bon_d = bone_detection.Bone_detection()
    
    with touch_lock:
        if raw_x == -1 or raw_y == -1:
            return
        click_x, click_y = raw_x, raw_y
        raw_x, raw_y = -1, -1

    # 右侧按钮坐标（全局）
    fan_d_start = (1520, 0, 1720, 150)
    fan_d_stop  = (1720, 0, 1920, 150)
    lig_a_start = (1520, 400, 1720, 550)
    lig_a_stop = (1720, 400, 1920, 550)
    # img_detection_start = (1520, 700, 1720, 850)
    # img_detection_stop = (1720, 700, 1920, 850)
    
    try:
        if fan_d_start[0] <= click_x <= fan_d_start[2] and fan_d_start[1] <= click_y <= fan_d_start[3]:
            # print("1")
            if not fan_d.is_alive() and not fan_d.working:
                print("人体检测开启")
                fan_d.start()
            else:
                print("人体检测已在运行，无需重复启动")

        elif fan_d_stop[0] <= click_x <= fan_d_stop[2] and fan_d_stop[1] <= click_y <= fan_d_stop[3]:
            # print("1-1")
            if fan_d.is_alive():
                print("人体检测关闭")
                fan_d.stop()
                fan_d = None
            else:
                return

        elif lig_a_start[0] <= click_x <= lig_a_start[2] and lig_a_start[1] <= click_y <= lig_a_start[3]:
            # print("2")
            if not lig_a.is_alive() and not lig_a.working:
                print("光照传感开启")
                lig_a.start()
            else:
                print("光照传感已在运行，无需重复启动")

        elif lig_a_stop[0] <= click_x <= lig_a_stop[2] and lig_a_stop[1] <= click_y <= lig_a_stop[3]:
            # print("2-2")
            if lig_a.is_alive():
                print("光照传感关闭")
                lig_a.stop()
                lig_a = None
            else:
                return
        
#         elif img_detection_start[0] <= click_x <= img_detection_start[2] and img_detection_start[1] <= click_y <= img_detection_start[3]:
#             # print("3")
#             # if not bon_d.is_alive() and not bon_d.working:  
#             #     print("骨骼检测开启")
#             #     bon_d.start()
#             # else:
#             #     print("骨骼检测已正在运行，无需重复启动")
#             if not model.is_alive() and not model.working:  
#                 print("骨骼检测开启")
#                 model.start()
#             else:
#                 print("骨骼检测已正在运行，无需重复启动")
            
        
#         elif img_detection_stop[0] <= click_x <= img_detection_stop[2] and img_detection_stop[1] <= click_y <= img_detection_stop[3]:
#             # print("3-3")
#             if model.is_alive():
#                 print("骨骼检测关闭")
#                 model.stop()
#                 model.release()
#                 model = None
#             else:
#                 return
            
    except Exception as e:
        print(f'发生错误：{str(e)}')
        
# ================= 核心图像处理函数（适配外部输入img） =================
def process_image(model: RKNNInferenceModel, processor: ImageProcessor, img: np.ndarray) -> Dict:
    """
    处理单张输入图像（外部程序调用核心函数）
    Args:
        model: 初始化后的RKNN模型实例
        processor: 图像处理实例
        img: 输入图像（np.ndarray，BGR格式，与cv2.imread/视频帧格式一致）
    Returns:
        处理结果字典：
        {
            "status": "success/failed",
            "max_conf": 最高置信度(float, <0.2时为0.0),
            "class_id": 类别ID(int, <0.2时为-1),
            "class_name": 类别名称(str, <0.2时为"none"),
            "detections": 检测框列表（仅保留置信度≥0.2的）
        }
    """
    result = {
        "status": "success",
        "max_conf": 0.0,
        "class_id": -1,
        "class_name": "none",
        "detections": []
    }
    try:
        img_h, img_w = img.shape[:2]
        
        # 1. 预处理
        input_tensor, (scale, pad_left, pad_top, new_w, new_h) = processor.preprocess(img)
        
        # 2. 模型推理
        outputs = model.inference(input_tensor)
        if outputs is None:
            raise RuntimeError("Inference failed")
        
        # 3. 后处理解码
        boxes, scores = processor.decode_outputs_optimized(outputs)
        
        if len(boxes) > 0:
            # 4. 获取最高置信度（float，过滤<0.2）
            max_conf, class_id, class_name = model.get_max_confidence(scores)
            result["max_conf"] = max_conf
            result["class_id"] = class_id
            result["class_name"] = class_name
            
            # 仅当最高置信度≥0.2时，处理检测框
            if max_conf >= 0.2:
                # 5. 置信度过滤（≥CONF_THRESHOLD）
                max_scores_per_box = np.max(scores, axis=1)
                class_ids = np.argmax(scores, axis=1)
                mask = max_scores_per_box >= CONF_THRESHOLD
                boxes = boxes[mask]
                max_scores_per_box = max_scores_per_box[mask]
                class_ids = class_ids[mask]
                
                if len(boxes) > 0:
                    # 6. NMS过滤
                    keep = processor.nms(boxes, max_scores_per_box, NMS_THRESHOLD)
                    boxes = boxes[keep]
                    max_scores_per_box = max_scores_per_box[keep]
                    class_ids = class_ids[keep]
                    
                    # 7. 还原检测框到原图
                    boxes = processor.restore_boxes_to_original(boxes, scale, pad_left, pad_top, img_h, img_w)
                    
                    # 8. 过滤无效框
                    boxes, max_scores_per_box, class_ids = processor.filter_valid_boxes(
                        boxes, max_scores_per_box, class_ids, img_h, img_w
                    )
                    
                    # 9. 记录检测框（仅保留≥0.2的）
                    detections = []
                    for box, score, cls_id in zip(boxes, max_scores_per_box, class_ids):
                        if score >= 0.2:
                            x1, y1, x2, y2 = box.astype(int)
                            detections.append({
                                "class": CLASS_NAMES[cls_id],
                                "score": float(score),
                                "bbox": [int(x1), int(y1), int(x2), int(y2)]
                            })
                    result["detections"] = detections
        
    except Exception as e:
        result["status"] = "failed"
        result["error"] = str(e)
        print(f"[Error] Image process failed: {str(e)}")
    
    return result
# ===================== 绘制按钮 =====================
def button():
    try:
        panel = np.ones((SCREEN_H, 400, 3), np.uint8) * 240
        cv2.rectangle(panel, (0, 0), (200, 150), (0,255,0), -1)
        cv2.rectangle(panel, (200, 0), (400, 150), (0,0,255), -1)
        cv2.rectangle(panel, (0, 350), (200, 500), (0,255,0), -1)
        cv2.rectangle(panel, (200, 350), (400, 500), (0,0,255), -1)
        # cv2.rectangle(panel, (0, 700), (200, 850), (0,255,0), -1)
        # cv2.rectangle(panel, (200, 700), (400, 850), (0,0,255), -1)
        cv2.putText(panel, "fan_on", (40, 75), 0, 1, (255,255,255), 3)  
        cv2.putText(panel, "fan_off",  (270, 75), 0, 1, (255,255,255), 3) 
        cv2.putText(panel, "light_on", (40, 425), 0, 1, (255,255,255), 3)  
        cv2.putText(panel, "light_off",  (270, 425), 0, 1, (255,255,255), 3) 
        # cv2.putText(panel, "model_on", (40, 775), 0, 1, (255,255,255), 3)  
        # cv2.putText(panel, "model_off",  (270, 775), 0, 1, (255,255,255), 3)
        return panel
    except Exception as e:
        print(f'按钮绘制出错：{str(e)}')
        
# ===================== 主界面 =====================
def main():
    try:
        cam = camera_control.Camera_thread()
        model = RKNNInferenceModel('./model/best_npu.rknn')
        if not model.load_and_init_model():
            exit(1)
        processor = ImageProcessor()
        last_time = 0.0
        f_f = fall_fire_detection.Fall_fire_detection()
        f_f.start()
    except Exception as e:
        print("error：", str(e))
    try:
        # 启动触摸监听
        threading.Thread(target=touch_listener, daemon=True).start()
        cam.start()
        cv2.namedWindow("UI", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("UI", SCREEN_W, SCREEN_H)
    except Exception as e:
        print("UI初始化错误：", str(e))
        
    try:
        while True:
            frame = cam.get_frame()
            current_time = time.time()
            last_time = current_time
            result = process_image(model, processor, frame)
            if result["max_conf"] >= 0.3:
                print(f"检测结果 - 置信度: {result['max_conf']:.4f}, 类别: {result['class_name']}, 类别ID: {result['class_id']}")
                f_f.set_result(result['class_id'])
                
            frame2 = cv2.resize(frame, (VIDEO_W, SCREEN_H))
            # 右侧面板
            panel = button()
            # 拼接
            img = np.hstack((frame2, panel))
            cv2.imshow("UI", img)

            check_click()
            if cv2.waitKey(1) == 27:
                break
    except Exception as e:
        print("error：", str(e))
        
    finally:
        print("关闭中")
        f_f.stop()
        if model is not None:
            model.release()
        if fan_d is not None:
            fan_d.stop()
        if lig_a is not None:
            lig_a.stop()
        cam.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()