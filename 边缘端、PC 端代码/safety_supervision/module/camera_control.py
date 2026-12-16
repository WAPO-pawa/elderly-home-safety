import time
import cv2
import threading
import ipywidgets as widgets
import numpy as np
from IPython.display import display
from queue import Queue, Full, Empty

class Camera_thread(threading.Thread):
    def __init__(self, camera_id=0, width=640, height=480, queue_size=1):
        # queue_size: 帧缓存队列长度（默认1，只保留最新帧）
        super().__init__()
        self.daemon = True
        self.working = True
        # Queue：线程安全队列，避免画面割裂
        self.frame_queue = Queue(maxsize=queue_size)
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"摄像头 {camera_id} 打开失败，请检查连接")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        test_ret, test_image = self.cap.read()
        if test_ret:
            real_h, real_w = test_image.shape[:2]
            print(f"摄像头初始化成功 | 实际分辨率: {real_w}x{real_h}")

    def run(self):
        while self.working:
            try:
                ret, image = self.cap.read()
                if not ret:
                    time.sleep(0.5)
                    continue
                try:
                    self.frame_queue.put_nowait(image)
                except Full:
                    # 队列满了，先丢弃旧帧再推送新帧
                    self.frame_queue.get_nowait()
                    self.frame_queue.put_nowait(image)
                time.sleep(0.01)
            except Exception as e:
                print(f"摄像头采集异常: {str(e)}")
                time.sleep(1)

    def get_frame(self):
        try:
            return self.frame_queue.get_nowait()
        except Empty:
            return None
        
    def show_once(self):
        try:
            image = self.get_frame()
            if image is not None: 
                imgbox = widgets.Image()
                display(imgbox)
                imgbox.value = cv2.imencode('.jpg', image)[1].tobytes()
            else:
                print("未获取到有效画面")
        except Exception as e:
            print(f"显示失败: {str(e)}")

    def stop(self):
        try:
            self.working = False
            time.sleep(0.1)
            if self.cap.isOpened():
                self.cap.release()
            self.join()
            print("摄像头已安全释放")
        except Exception as e:
            print(str(e))