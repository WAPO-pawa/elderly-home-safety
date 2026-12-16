import threading
import time
from module import control_modules 

class Fall_detection(threading.Thread):
    def __init__(self):
        super().__init__()
        self.daemon = True
        self._result_lock = threading.Lock()
        self._latest_result = None 
        self._working = False       
        self.light = control_modules.Big_light() 

    def set_result(self, new_result):
        # 对外接口
        with self._result_lock:
            self._latest_result = new_result

    def _get_result(self):
        # 获取新信号
        with self._result_lock:
            return self._latest_result

    def _control_light(self):
        # 控制灯光
        try:
            current_result = self._get_result()
            with self._result_lock:
                # 判断先快照，防止中途被修改
                res = self._latest_result 
            if res is not None:
                if res == 2:
                    self.light.r_light_open()
                    for _ in range(10):
                        if not self._working:
                            return
                        time.sleep(0.1)
                    self.light.r_light_close()
                else:
                    self.light.r_light_close()
            else:
                self.light.r_light_close()
        except Exception as e:
            print(f"[灯光控制错误] {str(e)}")
            
    def run(self):
        self._working = True
        print("摔倒检测已启用")
        while self._working:
            self._control_light()
            time.sleep(0.5) 
        self.light.r_light_close()
        print("摔倒检测系统已安全退出")

    def stop(self):
        # 对外接口,越式关闭
        self._working = False
        print("正在停止摔倒检测...")