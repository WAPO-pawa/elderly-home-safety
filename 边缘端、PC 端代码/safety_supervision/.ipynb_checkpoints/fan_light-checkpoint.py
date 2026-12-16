from module import control_modules
import time
import serial
import threading

class Human_detection(threading.Thread):
    def __init__(self):
        super().__init__()
        self.working = False
        self.bod = control_modules.Body_detection()
        self.fan = control_modules.Fan_control()
        
    def run(self):
        self.working = True
        try:
            while self.working:
                status_var = self.bod.get_data()
                if not self.working:
                    break
                if status_var == 0:
                    self.fan.power_on()
                    time.sleep(0.5)
                    self.fan.fopen()
                else:
                    time.sleep(1)
                    self.fan.fclose()
                time.sleep(4)
        except Exception as e:
            print(str(e))
            
    def stop(self):
        try:
            if self.working:
                self.working = False
                self.fan.fclose()
                print("人体检测线程已停止")
            else:
                print("人体检测线程未运行")
        except Exception as e:
            print(str(e))
            
class Light_automatic(threading.Thread):
    def __init__(self):
        super().__init__()
        self.working = False
        self.ill = control_modules.Illuminator_control()
        self.b_l = control_modules.Big_light()
    
    def run(self):
        self.working = True
        while self.working:
            try:
                beam_var = self.ill.get_beam_data()
                if beam_var is not None:
                    if beam_var >= 100:
                        self.b_l.y_light_close()
                    else:
                        self.b_l.y_light_open()
                time.sleep(0.1)
            except Exception as e:
                print(str(e))
                if not self.working:  
                    break
                
    def stop(self):
        try:
            if self.working:
                self.working = False
                self.b_l.y_light_close()
                print('光照感应结束')
            else:
                print("光照传感线程未运行")
        except Exception as e:
            print(str(e))