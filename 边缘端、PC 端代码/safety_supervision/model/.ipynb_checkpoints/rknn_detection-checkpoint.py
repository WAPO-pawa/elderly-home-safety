from rknnlite.api import RKNNLite
import cv2
import threading
import numpy as np
import time
from queue import Queue, Empty
import logging

# ===================== 日志配置 =====================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

class Rknn_detection(threading.Thread):
    # ===================== 集中化配置 =====================
    CONFIG = {
        "RKNN_MODEL": "./best_npu.rknn",
        "CLASS_NAMES": ["fire", "smoke", "fall"],
        "INPUT_SIZE": 320,
        "BASE_CONF_THRESH": 0.25,
        "FIRE_HARD_THRESH": 0.6,
        "FIRE_AREA_RATIO": 1/15,       # 火灾面积阈值
        "FIRE_BRIGHTNESS_THRESH": 110, # 火灾亮度阈值
        "SMOKE_MIN_CONF": 0.4,         # 烟雾最低置信度
        "NMS_IOU_THRESH": 0.5,         # 非极大值抑制IOU阈值
        "DETECT_INTERVAL": 0.1,        # 检测间隔
        "MAX_RESULT_SIZE": 10          # 结果队列最大长度
    }

    def __init__(self, custom_config=None):
        super().__init__()
        if custom_config:
            self.CONFIG.update(custom_config)
        # 线程与图像变量
        self.camera_img = None
        self.processed_img = None
        self.working = False
        self.rknn = None
        self.lock = threading.Lock()
        self.last_detect_time = 0

        # ===================== 线程安全队列 =====================
        self.results = Queue(maxsize=self.CONFIG["MAX_RESULT_SIZE"])
        self.result_event = threading.Event()

        # ===================== 预分配内存 =====================
        self.input_buffer = np.zeros((1, self.CONFIG["INPUT_SIZE"], self.CONFIG["INPUT_SIZE"], 3), dtype=np.float32)
        self.scale_w = 1.0
        self.scale_h = 1.0

        # 初始化模型
        self.init_model()

    def init_model(self):
        """初始化模型"""
        try:
            self.rknn = RKNNLite(verbose=False)
            ret = self.rknn.load_rknn(self.CONFIG["RKNN_MODEL"])
            if ret != 0:
                raise Exception(f"模型加载失败：{self.CONFIG['RKNN_MODEL']}")
            # 多核NPU初始化（rk3399Pro支持，大幅提升推理速度）
            ret = self.rknn.init_runtime(
                target='rk3399Pro',
                core_mask=RKNNLite.NPU_CORE_0 | RKNNLite.NPU_CORE_1
            )
            if ret != 0:
                raise Exception("RKNN 运行环境初始化失败")
            logger.info("模型初始化完成")
        except Exception as e:
            logger.error(f"模型初始化异常：{str(e)}")
            self.rknn = None

    def set_img(self, img_input):
        """设置待检测图像"""
        with self.lock:
            try:
                # 路径/帧 兼容处理
                if isinstance(img_input, str):
                    self.camera_img = cv2.imread(img_input)
                    if self.camera_img is None:
                        logger.error(f"图片读取失败：{img_input}")
                        return False
                elif isinstance(img_input, np.ndarray):
                    self.camera_img = img_input.copy()
                else:
                    logger.error(f"输入类型不支持：{type(img_input)}")
                    return False

                # 空图像校验
                orig_h, orig_w = self.camera_img.shape[:2]
                if orig_h == 0 or orig_w == 0:
                    logger.error("输入图像尺寸无效")
                    return False

                # 提前计算缩放因子（避免推理时重复计算）
                self.scale_w = orig_w / self.CONFIG["INPUT_SIZE"]
                self.scale_h = orig_h / self.CONFIG["INPUT_SIZE"]
                return True
            except Exception as e:
                logger.error(f"图片解析异常：{str(e)}")
                return False

    def get_processed_img(self):
        """获取处理后的图像"""
        with self.lock:
            return self.processed_img.copy() if self.processed_img is not None else None

    # ===================== 函数拆分 =====================
    def _preprocess(self, img):
        """图像预处理"""
        img_resized = cv2.resize(img, (self.CONFIG["INPUT_SIZE"], self.CONFIG["INPUT_SIZE"]), interpolation=cv2.INTER_LINEAR)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        # 复用预分配缓冲区
        self.input_buffer[0] = img_rgb.astype(np.float32) / 255.0
        return self.input_buffer

    def _infer(self, img_input):
        """模型推理（异常隔离）"""
        try:
            return self.rknn.inference(inputs=[img_input])
        except Exception as e:
            logger.error(f"推理执行异常：{str(e)}")
            return None

    def _postprocess(self, output, orig_h, orig_w):
        """模型输出解析（坐标还原、置信度过滤）"""
        results = []
        output = output.reshape(-1, 85)
        for det in output:
            xc, yc, w, h, obj_conf = det[:5]
            cls_probs = det[5:]
            cls_id = int(np.argmax(cls_probs))
            cls_conf = float(cls_probs[cls_id])
            conf = float(obj_conf * cls_conf)

            if conf < self.CONFIG["BASE_CONF_THRESH"]:
                continue

            # 坐标还原（复用提前计算的缩放因子）
            x1 = int((xc - w / 2) * self.scale_w)
            y1 = int((yc - h / 2) * self.scale_h)
            x2 = int((xc + w / 2) * self.scale_w)
            y2 = int((yc + h / 2) * self.scale_h)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(orig_w, x2), min(orig_h, y2)

            results.append({
                "label": self.CONFIG["CLASS_NAMES"][cls_id],
                "conf": round(conf, 2),
                "bbox": [x1, y1, x2, y2]
            })
        return results

    def _filter_business_rules(self, results, img):
        """业务规则过滤（火灾/烟雾智能判断）"""
        filtered = []
        orig_h, orig_w = img.shape[:2]
        for res in results:
            label = res["label"]
            conf = res["conf"]
            bbox = res["bbox"]

            # 火灾严格过滤
            if label == "fire":
                if conf < self.CONFIG["FIRE_HARD_THRESH"]:
                    continue
                # 面积过滤 + 亮度判断
                x1, y1, x2, y2 = bbox
                box_area = (x2 - x1) * (y2 - y1)
                if box_area > orig_w * orig_h * self.CONFIG["FIRE_AREA_RATIO"]:
                    roi = img[y1:y2, x1:x2]
                    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                    avg_brightness = float(np.mean(gray_roi))
                    if avg_brightness < self.CONFIG["FIRE_BRIGHTNESS_THRESH"]:
                        label = "smoke"
                        conf = max(conf, self.CONFIG["SMOKE_MIN_CONF"])
            filtered.append({"label": label, "conf": conf, "bbox": bbox})
        return filtered

    def _nms(self, detections):
        """非极大值抑制"""
        if not detections:
            return []
        boxes = [d["bbox"] for d in detections]
        scores = [d["conf"] for d in detections]
        indices = cv2.dnn.NMSBoxes(boxes, scores, self.CONFIG["BASE_CONF_THRESH"], self.CONFIG["NMS_IOU_THRESH"])
        if len(indices) == 0:
            return []
        indices = indices.flatten()
        return [detections[i] for i in indices]

    # ===================== 核心检测函数 =====================
    def detect(self):
        """单张图片检测（全流程优化）"""
        if not self.rknn:
            logger.error("模型未初始化")
            return []

        # 线程安全获取图像
        with self.lock:
            if self.camera_img is None:
                return []
            img = self.camera_img.copy()

        orig_h, orig_w = img.shape[:2]
        try:
            # 预处理 → 推理 → 解析 → 业务过滤 → NMS去重
            img_input = self._preprocess(img)
            outputs = self._infer(img_input)
            if not outputs:
                return []

            raw_results = self._postprocess(outputs[0], orig_h, orig_w)
            rule_results = self._filter_business_rules(raw_results, img)
            final_results = self._nms(rule_results)

            # 存储结果
            if self.results.full():
                self.results.get_nowait()
            self.results.put(final_results)
            self.result_event.set()
            return final_results

        except Exception as e:
            logger.error(f"检测流程异常：{str(e)}")
            return []

    # ===================== 结果获取接口 =====================
    def get_result(self, timeout=None):
        """获取最新检测结果（统一返回列表，无None）"""
        try:
            return self.results.get(timeout=timeout)
        except Empty:
            return []

    def get_all_results(self):
        """获取所有历史结果（线程安全）"""
        all_res = []
        while not self.results.empty():
            all_res.append(self.results.get_nowait())
        return all_res

    # ===================== 线程运行优化 =====================
    def run(self):
        """线程运行函数（动态休眠，降低CPU占用）"""
        if not self.rknn:
            logger.error("模型未初始化，无法启动检测线程")
            return

        self.working = True
        logger.info("检测线程已启动")

        try:
            while self.working:
                # 无图像时休眠，避免无效循环
                with self.lock:
                    has_img = self.camera_img is not None
                if not has_img:
                    time.sleep(0.1)
                    continue

                # 动态休眠，精准控制检测间隔
                current_time = time.time()
                elapsed = current_time - self.last_detect_time
                if elapsed >= self.CONFIG["DETECT_INTERVAL"]:
                    self.detect()
                    self.last_detect_time = current_time
                else:
                    time.sleep(max(0.001, self.CONFIG["DETECT_INTERVAL"] - elapsed))
        except Exception as e:
            logger.error(f"检测线程异常：{str(e)}")
        finally:
            self.working = False
            logger.info("检测线程已停止")

    def stop(self):
        """停止检测线程"""
        self.working = False
        self.join(timeout=2.0)

    def release(self):
        """释放资源（优化：容错处理）"""
        self.stop()
        if self.rknn:
            try:
                self.rknn.release()
                logger.info("模型资源已释放")
            except Exception as e:
                logger.warning(f"模型资源释放失败：{str(e)}")


if __name__ == "__main__":
#     logger.info("===== 测试模式 1: 单次检测 =====")
#     detector = Rknn_detection()
#     if not detector.rknn:
#         exit(1)

#     result = detector.detect()
    # logger.info("===== 识别结果 =====")
    # if not result:
    #     logger.info("无有效检测目标")
    # else:
    #     for idx, item in enumerate(result):
    #         logger.info(f"[{idx+1}] 类别：{item['label']}，置信度：{item['conf']}，坐标：{item['bbox']}")

    # logger.info("\n===== 测试模式 2: 多线程持续检测 =====")
    detector2 = Rknn_detection()
    detector2.set_img("./testimg/01.jpg")
    detector2.start()

    try:
        for i in range(5):
            time.sleep(0.5)
            result = detector2.get_result()
            if result:
                logger.info(f"\n第 {i+1} 次检测结果:")
                for item in result:
                    logger.info(f"  - {item['label']}: {item['conf']}")
            else:
                logger.info(f"\n第 {i+1} 次检测：无结果")
    except KeyboardInterrupt:
        logger.info("\n用户中断")
    finally:
        detector2.release()

    logger.info("\n===== 测试完成 =====")