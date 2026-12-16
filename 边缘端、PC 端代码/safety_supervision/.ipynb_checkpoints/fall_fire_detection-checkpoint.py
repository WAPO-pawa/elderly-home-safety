import threading
import time
from module import control_modules 

class Fall_fire_detection(threading.Thread):
    def __init__(self):
        super().__init__()
        self.daemon = True
        self.result_lock = threading.Lock()
        self.latest_result = None 
        self.working = False       
        self.light = control_modules.Big_light() 
        self.door_lock = control_modules.Door_lock() 

    def set_result(self, new_result):
        # 对外接口
        with self.result_lock:
            self.latest_result = new_result

    def _get_result(self):
        # 获取新信号
        with self.result_lock:
            return self.latest_result

    def _control_light(self):
        # 控制灯光
        try:
            self.light.r_light_open()
            time.sleep(0.5)
            self.light.r_light_close()
            time.sleep(0.5)
        finally:
            # 无论中途是否退出，都强制关闭灯光
            self.light.r_light_close()
            
    def run(self):
        try:
            self.working = True
            print("摔倒、火灾检测已启用")
            while self.working:
                current_result = self._get_result()
                try:
                    if current_result is not None:
                        if current_result == 0 or current_result == 1:
                            print("检测到火情！")
                            self.door_lock.lock_open()
                            time.sleep(1)
                            self.light.r_light_open()
                        else:
                            self._control_light()
                    else:
                        print("result为空")
                    time.sleep(1) 
                except Exception as e:
                    print(f"error: {str(e)}")  
            self.light.r_light_close()
            time.sleep(0.2)
            self.door_lock.lock_close()
            print("摔倒、火灾检测系统已安全退出")
        except Exception as e:
            print(f"摔倒、火灾检测启动失败，error: {str(e)}")

    def stop(self):
        # 对外接口,越式关闭
        print("正在停止摔倒检测...")
        self.working = False
        self.light.r_light_close()
        time.sleep(0.2)
        self.door_lock.lock_close()