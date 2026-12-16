# -*- coding: utf-8 -*-
import sys
sys.path.append("/usr/local/lib/python3.7/dist-packages")

import cv2
import numpy as np
import os
import threading
from rknn.api import RKNN
from typing import Tuple, List, Dict, Optional

# ================= 全局配置 =================
MODEL_PATH = "best_npu.rknn"
INPUT_SIZE = 320
CLASS_NAMES = ["fire", "smoke", "fall"]
CONF_THRESHOLD = 0.3  
NMS_THRESHOLD = 0.5
OUTPUT_DIR = "final_results_v2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# YOLOv5 Parameters for 320x320
STRIDES = [8, 16, 32]
ANCHORS = np.array([
    [[10,13], [16,30], [33,23]],
    [[30,61], [62,45], [59,119]],
    [[116,90], [156,198], [373,326]]
], dtype=np.float32)
REG_MAX = 16

# ================= 模型管理类 =================
class RKNNInferenceModel:
    """RKNN模型管理类：负责模型加载、初始化、推理及置信度计算"""
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.rknn: Optional[RKNN] = None
        self.is_initialized = False
        self.inference_lock = threading.Lock()  # 推理锁保证线程安全
    
    def load_and_init_model(self) -> bool:
        """加载并初始化RKNN模型"""
        try:
            self.rknn = RKNN()
            print(f"[Model] Loading model: {self.model_path}")
            if self.rknn.load_rknn(self.model_path) != 0:
                raise RuntimeError("Load model failed!")
            
            if self.rknn.init_runtime() != 0:
                raise RuntimeError("Init runtime failed!")
            
            self.is_initialized = True
            print("[Model] Model initialized successfully!")
            return True
        except Exception as e:
            print(f"[Model] Init failed: {str(e)}")
            return False
    
    def inference(self, input_tensor: np.ndarray) -> Optional[List[np.ndarray]]:
        """模型推理（线程安全）
        Args:
            input_tensor: 预处理后的输入张量
        Returns:
            模型输出结果列表，失败返回None
        """
        if not self.is_initialized or self.rknn is None:
            print("[Model] Model not initialized!")
            return None
        
        with self.inference_lock:  # 加锁保证多线程下推理安全
            try:
                outputs = self.rknn.inference(inputs=[input_tensor])
                return outputs
            except Exception as e:
                print(f"[Model] Inference error: {str(e)}")
                return None
    
    def get_max_confidence(self, scores: np.ndarray) -> Tuple[float, int, str]:
        """获取置信度最高值及对应类别
        Args:
            scores: 所有检测框的类别得分矩阵 (n, 3)
        Returns:
            (最高置信度, 类别ID, 类别名称)
        """
        if scores.size == 0:
            return 0.0, -1, "none"
        
        # 计算每个框的最高得分
        max_scores_per_box = np.max(scores, axis=1)
        # 全局最高得分索引
        max_idx = np.argmax(max_scores_per_box)
        # 最高得分值
        max_conf = max_scores_per_box[max_idx]
        # 对应类别ID
        class_id = np.argmax(scores[max_idx])
        # 对应类别名称
        class_name = CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else "unknown"
        
        return float(max_conf), int(class_id), class_name
    
    def release(self):
        """释放模型资源"""
        if self.rknn is not None:
            self.rknn.release()
            self.is_initialized = False
            print("[Model] Model released!")

# ================= 图像处理类 =================
class ImageProcessor:
    """图像处理类：负责图像预处理、后处理、绘制检测结果"""
    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        """sigmoid激活函数"""
        return 1 / (1 + np.exp(-x))
    
    @staticmethod
    def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
        """softmax激活函数"""
        e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return e_x / np.sum(e_x, axis=axis, keepdims=True)
    
    @staticmethod
    def preprocess(img: np.ndarray) -> Tuple[np.ndarray, Tuple[float, int, int, int, int]]:
        """图像预处理：缩放、填充、格式转换
        Returns:
            (输入张量, (缩放比例, 左填充, 上填充, 新宽度, 新高度))
        """
        h0, w0 = img.shape[:2]
        scale = min(INPUT_SIZE / h0, INPUT_SIZE / w0)
        new_h, new_w = int(h0 * scale), int(w0 * scale)
        
        # Letterbox padding
        img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_h = (INPUT_SIZE - new_h) / 2
        pad_w = (INPUT_SIZE - new_w) / 2
        top = int(round(pad_h - 0.1))
        bottom = int(round(pad_h + 0.1))
        left = int(round(pad_w - 0.1))
        right = int(round(pad_w + 0.1))
        
        img_padded = cv2.copyMakeBorder(
            img_resized, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        
        # BGR to RGB
        img_rgb = cv2.cvtColor(img_padded, cv2.COLOR_BGR2RGB)
        input_tensor = np.expand_dims(img_rgb, axis=0)
        
        return input_tensor, (scale, left, top, new_w, new_h)
    
    @staticmethod
    def decode_outputs_optimized(outputs: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """解码模型输出为检测框和得分"""
        all_boxes = []
        all_scores = []
        
        for i in range(3):
            # Get features
            bbox_feat = np.array(outputs[i*2]).squeeze()  # (64, h, w)
            cls_feat = np.array(outputs[i*2+1]).squeeze()  # (3, h, w)
            
            h, w = bbox_feat.shape[1], bbox_feat.shape[2]
            stride = STRIDES[i]
            anchors = ANCHORS[i]
            
            # Transpose to (h, w, c)
            bbox_feat = bbox_feat.transpose(1, 2, 0)  # (h, w, 64)
            cls_feat = cls_feat.transpose(1, 2, 0)    # (h, w, 3)
            
            # DFL decode for bbox
            bbox_feat = bbox_feat.reshape(h, w, 4, REG_MAX)
            bbox_feat = ImageProcessor.softmax(bbox_feat, axis=-1)
            dfl_coords = np.arange(REG_MAX, dtype=np.float32)
            bbox_pred = np.sum(bbox_feat * dfl_coords, axis=-1)  # (h, w, 4)
            
            # Generate grid
            grid_y, grid_x = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
            grid = np.stack([grid_x, grid_y], axis=-1).astype(np.float32)  # (h, w, 2)
            
            # Process each anchor
            for a_idx in range(3):
                anchor = anchors[a_idx]
                
                # Decode xywh
                pred_xy = bbox_pred[..., :2]
                pred_wh = bbox_pred[..., 2:]
                
                xy = (ImageProcessor.sigmoid(pred_xy) * 2 - 0.5 + grid) * stride
                wh = (ImageProcessor.sigmoid(pred_wh) * 2) ** 2 * anchor
                
                # Convert to x1y1x2y2
                x1y1 = xy - wh / 2
                x2y2 = xy + wh / 2
                boxes = np.concatenate([x1y1, x2y2], axis=-1).reshape(-1, 4)
                
                # Decode scores
                scores = ImageProcessor.sigmoid(cls_feat).reshape(-1, 3)
                
                all_boxes.append(boxes)
                all_scores.append(scores)
        
        return np.concatenate(all_boxes, axis=0), np.concatenate(all_scores, axis=0)
    
    @staticmethod
    def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
        """非极大值抑制"""
        if len(boxes) == 0:
            return []
        
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
        
        return keep
    
    @staticmethod
    def restore_boxes_to_original(
        boxes: np.ndarray, 
        scale: float, 
        pad_left: int, 
        pad_top: int, 
        img_h: int, 
        img_w: int
    ) -> np.ndarray:
        """将检测框还原到原始图像尺寸"""
        # 减去填充并缩放回原尺寸
        boxes[:, 0] = (boxes[:, 0] - pad_left) / scale
        boxes[:, 1] = (boxes[:, 1] - pad_top) / scale
        boxes[:, 2] = (boxes[:, 2] - pad_left) / scale
        boxes[:, 3] = (boxes[:, 3] - pad_top) / scale
        
        # 裁剪到图像边界
        boxes[:, 0] = np.clip(boxes[:, 0], 0, img_w)
        boxes[:, 1] = np.clip(boxes[:, 1], 0, img_h)
        boxes[:, 2] = np.clip(boxes[:, 2], 0, img_w)
        boxes[:, 3] = np.clip(boxes[:, 3], 0, img_h)
        
        return boxes
    
    @staticmethod
    def filter_valid_boxes(boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, img_h: int, img_w: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """过滤无效框（过大的框）"""
        valid_boxes = []
        valid_scores = []
        valid_class_ids = []
        
        for box, score, cls_id in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = box
            box_w = x2 - x1
            box_h = y2 - y1
            # 过滤超过图像90%尺寸的框
            if box_w < img_w * 0.9 and box_h < img_h * 0.9:
                valid_boxes.append(box)
                valid_scores.append(score)
                valid_class_ids.append(cls_id)
        
        return (
            np.array(valid_boxes) if valid_boxes else np.array([]),
            np.array(valid_scores) if valid_scores else np.array([]),
            np.array(valid_class_ids) if valid_class_ids else np.array([])
        )
    
    @staticmethod
    def draw_detections(img: np.ndarray, boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray) -> np.ndarray:
        """绘制检测框和标签"""
        colors = [(0,0,255), (0,165,255), (0,255,0)]  # fire(red), smoke(orange), fall(green)
        
        for box, score, cls_id in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = box.astype(int)
            cls_name = CLASS_NAMES[cls_id]
            color = colors[cls_id]
            
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{cls_name}: {score:.2f}"
            (w, h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(img, (x1, y1 - h - baseline), (x1 + w, y1), color, -1)
            cv2.putText(img, label, (x1, y1 - baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
        
        return img

# ================= 图像处理线程 =================
class ImageProcessThread(threading.Thread):
    """图像处理线程：处理单张图片的完整流程"""
    def __init__(
        self, 
        thread_id: int,
        img_path: str,
        model: RKNNInferenceModel,
        processor: ImageProcessor,
        output_dir: str
    ):
        super().__init__()
        self.thread_id = thread_id
        self.img_path = img_path
        self.model = model
        self.processor = processor
        self.output_dir = output_dir
        self.result: Dict = {}  # 存储处理结果
    
    def run(self):
        """线程执行函数：处理单张图片"""
        print(f"\n[Thread-{self.thread_id}] Processing: {self.img_path}")
        try:
            # 1. 读取图像
            img = cv2.imread(self.img_path)
            if img is None:
                raise ValueError("Image read failed")
            img_h, img_w = img.shape[:2]
            
            # 2. 预处理
            input_tensor, (scale, pad_left, pad_top, new_w, new_h) = self.processor.preprocess(img)
            
            # 3. 模型推理
            outputs = self.model.inference(input_tensor)
            if outputs is None:
                raise RuntimeError("Inference failed")
            
            # 4. 后处理解码
            boxes, scores = self.processor.decode_outputs_optimized(outputs)
            
            if len(boxes) == 0:
                print(f"[Thread-{self.thread_id}] No objects detected")
                self.result = {"status": "success", "max_conf": 0.0, "max_class": "none", "detections": []}
            else:
                # 5. 获取最高置信度
                max_conf, max_class_id, max_class_name = self.model.get_max_confidence(scores)
                print(f"[Thread-{self.thread_id}] Max confidence: {max_conf:.2f} ({max_class_name})")
                
                # 6. 置信度过滤
                max_scores_per_box = np.max(scores, axis=1)
                class_ids = np.argmax(scores, axis=1)
                mask = max_scores_per_box >= CONF_THRESHOLD
                boxes = boxes[mask]
                max_scores_per_box = max_scores_per_box[mask]
                class_ids = class_ids[mask]
                
                print(f"[Thread-{self.thread_id}] Detected {len(boxes)} objects before NMS")
                
                if len(boxes) > 0:
                    # 7. NMS过滤
                    keep = self.processor.nms(boxes, max_scores_per_box, NMS_THRESHOLD)
                    boxes = boxes[keep]
                    max_scores_per_box = max_scores_per_box[keep]
                    class_ids = class_ids[keep]
                    
                    print(f"[Thread-{self.thread_id}] Detected {len(boxes)} objects after NMS")
                    
                    # 8. 还原检测框到原图
                    boxes = self.processor.restore_boxes_to_original(boxes, scale, pad_left, pad_top, img_h, img_w)
                    
                    # 9. 过滤无效框
                    boxes, max_scores_per_box, class_ids = self.processor.filter_valid_boxes(
                        boxes, max_scores_per_box, class_ids, img_h, img_w
                    )
                    
                    # 10. 绘制检测结果
                    if len(boxes) > 0:
                        img = self.processor.draw_detections(img, boxes, max_scores_per_box, class_ids)
                        # 记录检测结果
                        detections = []
                        for box, score, cls_id in zip(boxes, max_scores_per_box, class_ids):
                            x1, y1, x2, y2 = box.astype(int)
                            detections.append({
                                "class": CLASS_NAMES[cls_id],
                                "score": float(score),
                                "bbox": [int(x1), int(y1), int(x2), int(y2)]
                            })
                            print(f"[Thread-{self.thread_id}] - {CLASS_NAMES[cls_id]}: {score:.2f} at ({x1},{y1},{x2},{y2})")
                    else:
                        detections = []
                        print(f"[Thread-{self.thread_id}] No valid objects after filtering")
                else:
                    detections = []
                
                self.result = {
                    "status": "success",
                    "max_conf": max_conf,
                    "max_class": max_class_name,
                    "detections": detections
                }
            
            # 11. 保存结果
            img_name = os.path.basename(self.img_path)
            output_path = os.path.join(self.output_dir, f"result_{img_name}")
            cv2.imwrite(output_path, img)
            print(f"[Thread-{self.thread_id}] Saved result: {output_path}")
            
        except Exception as e:
            print(f"[Thread-{self.thread_id}] Error: {str(e)}")
            self.result = {"status": "failed", "error": str(e)}

# ================= 主函数 =================
def main():
    # 1. 初始化模型
    model = RKNNInferenceModel(MODEL_PATH)
    if not model.load_and_init_model():
        sys.exit(1)
    
    # 2. 初始化图像处理工具
    processor = ImageProcessor()
    
    # 3. 待处理图像列表
    image_files = ["./testimg/01.jpg", "./testimg/02.jpg", "./testimg/03.jpg"]
    
    # 4. 创建并启动图像处理线程
    threads = []
    for idx, img_file in enumerate(image_files):
        if not os.path.exists(img_file):
            print(f"Skip: {img_file} not found")
            continue
        thread = ImageProcessThread(
            thread_id=idx+1,
            img_path=img_file,
            model=model,
            processor=processor,
            output_dir=OUTPUT_DIR
        )
        threads.append(thread)
        thread.start()
    
    # 5. 等待所有线程完成
    for thread in threads:
        thread.join()
        print(f"\n[Main] Thread-{thread.thread_id} result: {thread.result}")
    
    # 6. 释放模型资源
    model.release()
    print("\n[Main] All done! Results saved to:", os.path.abspath(OUTPUT_DIR))

if __name__ == "__main__":
    main()