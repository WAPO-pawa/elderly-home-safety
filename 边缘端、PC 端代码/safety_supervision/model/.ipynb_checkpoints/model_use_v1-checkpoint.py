# -*- coding: utf-8 -*-
"""
火焰、烟雾、摔倒检测库 v1 - 多线程版本
功能：基于 RKNN 的实时目标检测
模块：图片处理、模型初始化、图片注入推理（三个独立线程）
"""

import cv2
import numpy as np
from rknn.api import RKNN
from threading import Thread, Lock
from queue import Queue, Empty
import time

RKNN_MODEL = './best2.rknn'
BOX_THRESH = 0.5
NMS_THRESH = 0.6
IMG_SIZE = 640
CLASSES = ('fire', 'smoke', 'fall')

class ImageProcessor:
    """图片处理类（独立线程）"""
    
    def __init__(self, img_size=640):
        self.img_size = img_size
        self.queue = Queue()
        self.result_queue = Queue()
        self.running = False
        self.thread = None
    
    def start(self):
        self.running = True
        self.thread = Thread(target=self._process_loop, daemon=True)
        self.thread.start()
    
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
    
    def add_image(self, img_path):
        self.queue.put(img_path)
    
    def _process_loop(self):
        while self.running:
            try:
                img_path = self.queue.get(timeout=0.1)
                result = self.preprocess(img_path)
                if result is not None:
                    self.result_queue.put({'img_path': img_path, 'img_data': result})
            except Empty:
                continue
            except Exception as e:
                print('图片处理错误：%s' % str(e))
    
    def preprocess(self, img_path):
        try:
            img = cv2.imread(img_path)
            if img is None:
                return None
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return cv2.resize(img_rgb, (self.img_size, self.img_size))
        except Exception as e:
            print('预处理失败：%s' % str(e))
            return None
    
    def get_result(self, timeout=0.1):
        try:
            return self.result_queue.get(timeout=timeout)
        except Empty:
            return None


class ModelInitializer:
    """模型初始化类（独立线程）"""
    
    def __init__(self, model_path='./best2.rknn'):
        self.model_path = model_path
        self.rknn = None
        self.ready = False
        self.lock = Lock()
        self.thread = None
        self.init_queue = Queue()
        self.result_queue = Queue()
    
    def start(self):
        self.thread = Thread(target=self._init_loop, daemon=True)
        self.thread.start()
    
    def _init_loop(self):
        while True:
            try:
                cmd = self.init_queue.get(timeout=0.1)
                if cmd == 'init':
                    self._initialize_model()
            except Empty:
                continue
            except Exception as e:
                print('初始化错误：%s' % str(e))
    
    def _initialize_model(self):
        with self.lock:
            try:
                print('加载模型：%s' % self.model_path)
                self.rknn = RKNN(verbose=False)
                ret = self.rknn.load_rknn(self.model_path)
                if ret != 0:
                    print('加载失败！错误码：%d' % ret)
                    self.result_queue.put({'success': False, 'error': 'load_failed'})
                    return
                
                print('初始化 NPU 环境...') 
                ret = self.rknn.init_runtime()
                if ret != 0:
                    print('初始化失败！错误码：%d' % ret)
                    self.result_queue.put({'success': False, 'error': 'init_failed'})
                    return
                
                print('模型加载完成')
                self.ready = True
                self.result_queue.put({'success': True})
            except Exception as e:
                print('模型初始化异常：%s' % str(e))
                self.result_queue.put({'success': False, 'error': str(e)})
    
    def init_model(self):
        self.init_queue.put('init')
    
    def wait_ready(self, timeout=30.0):
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                result = self.result_queue.get(timeout=0.1)
                if result.get('success'):
                    return True
                else:
                    return False
            except Empty:
                continue
        return False
    
    def get_rknn(self):
        with self.lock:
            return self.rknn
    
    def is_ready(self):
        return self.ready


class ImageInferrer:
    """图片注入推理类（独立线程）"""
    
    def __init__(self, box_thresh=0.5, nms_thresh=0.6):
        self.box_thresh = box_thresh
        self.nms_thresh = nms_thresh
        self.queue = Queue()
        self.result_queue = Queue()
        self.running = False
        self.thread = None
        self.rknn = None
        self.lock = Lock()
    
    def start(self):
        self.running = True
        self.thread = Thread(target=self._infer_loop, daemon=True)
        self.thread.start()
    
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
    
    def set_rknn(self, rknn):
        with self.lock:
            self.rknn = rknn
    
    def add_task(self, img_data):
        self.queue.put(img_data)
    
    def _infer_loop(self):
        while self.running:
            try:
                item = self.queue.get(timeout=0.1)
                img_path = item['img_path']
                img_data = item['img_data']
                result = self._inference(img_path, img_data)
                self.result_queue.put(result)
            except Empty:
                continue
            except Exception as e:
                print('推理错误：%s' % str(e))
    
    def _inference(self, img_path, img_data):
        try:
            with self.lock:
                if self.rknn is None:
                    return {'img_path': img_path, 'error': 'model_not_ready'}
                
                outputs = self.rknn.inference(inputs=[img_data])
            
            detections = self._post_process(outputs)
            results = self._parse_results(detections)
            
            return {
                'img_path': img_path,
                'results': results,
                'has_fire': any(r['class'] == 'fire' for r in results)
            }
        except Exception as e:
            return {'img_path': img_path, 'error': str(e)}
    
    def _post_process(self, outputs):
        output = outputs[0]
        output = np.transpose(output, (0, 2, 1))
        return output[0]
    
    def _nms_boxes(self, boxes, scores):
        x, y = boxes[:, 0], boxes[:, 1]
        w = boxes[:, 2] - boxes[:, 0]
        h = boxes[:, 3] - boxes[:, 1]
        areas = w * h
        order = scores.argsort()[::-1]
        keep = []
        
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x[i], x[order[1:]])
            yy1 = np.maximum(y[i], y[order[1:]])
            xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
            yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr <= self.nms_thresh)[0]
            order = order[inds + 1]
        
        return np.array(keep)
    
    def _parse_results(self, detections):
        boxes = detections[:, :4]
        scores = detections[:, 4]
        class_probs = detections[:, 5:]
        classes = np.argmax(class_probs, axis=1)
        
        pos = np.where(scores >= self.box_thresh)
        boxes, classes, scores = boxes[pos], classes[pos], scores[pos]
        
        if len(scores) > 0:
            keep = self._nms_boxes(boxes, scores)
            boxes, classes, scores = boxes[keep], classes[keep], scores[keep]
        
        results = []
        for i in range(len(boxes)):
            results.append({
                'class': CLASSES[classes[i]],
                'class_id': int(classes[i]),
                'score': float(scores[i]),
                'box': boxes[i].tolist()
            })
        return results
    
    def get_result(self, timeout=0.1):
        try:
            return self.result_queue.get(timeout=timeout)
        except Empty:
            return None


def has_fire(results):
    return results is not None and any(r['class'] == 'fire' for r in results)

def has_smoke(results):
    return results is not None and any(r['class'] == 'smoke' for r in results)

def has_fall(results):
    return results is not None and any(r['class'] == 'fall' for r in results)